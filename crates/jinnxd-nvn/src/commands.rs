//! Command buffers. Commands are recorded into host memory as plain data; the game's command and
//! control memory is only charged, so its free and used queries and its out-of-memory callback
//! behave as with the console's driver.
use super::{
    entries::{Driver, Entry},
    fields::u32_at,
    guest::{self, Result},
    memory, objects,
    record::{
        self, ARGUMENTS, Charge, Command, CompactRole, FLOATS, Header, MAX_RECORD_WORDS, Recorded,
        Run,
    },
};
use crate::{
    draw::{COLOR_TARGETS, STORAGE_BINDINGS, UNIFORM_BINDINGS, VERTEX_STREAMS},
    release::family::{SEPARATE_SAMPLER_BINDINGS, STAGES},
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed};
use rustc_hash::FxHashMap;
use std::{cell::RefCell, ops::Range, sync::Arc};

mod reach;
mod recordings;
mod storage;
pub(crate) use reach::{ExecChunk, ExecutionPlan, PendingAtSubmit, Unreached, prepare, reach};
pub(crate) use recordings::{
    Admitted, FinishedRecordings, Place, PrepareTarget, RecordingSnapshots,
};
use recordings::{Charged, Content};
pub(crate) use storage::Storage;
use storage::{Contents, Recent, Returned};

/// A finished recording, named to the game by its handle: its storage as the command buffer
/// wrote it. A recording holds at most `MAX_HELD_PER_CONTENT` times its contents: finishing one
/// takes the command buffer's vectors when they hold no more, and a copy otherwise. When its
/// last holder lets go of it, its emptied storage returns to the buffer that recorded it
/// (`storage::Returned`), whose next recordings take it.
#[derive(Default)]
pub(crate) struct Recording {
    pub(crate) storage: Storage,
    /// The fences of the recording's own plan.
    pub(crate) fences: usize,
    /// The generation of the command place whose content the recording is, when it is one.
    generation: u32,
    /// Where the storage returns.
    home: Option<Arc<Returned>>,
}
impl Recording {
    /// The command whose record starts at word `position`.
    pub(crate) fn command(&self, position: u32) -> &Command {
        Command::starting_at(&self.storage.words, position as usize)
    }
    /// A returned recording holding `storage`, emptied.
    fn returned(storage: Storage) -> Self {
        Self {
            storage,
            fences: 0,
            generation: 0,
            home: None,
        }
    }
    /// The recording emptied for its buffer's next recording, when nothing else holds it. A
    /// returned recording names no home, so the returned storage it sits in holds no reference
    /// to itself.
    fn emptied(mut recording: Arc<Self>) -> Option<Arc<Self>> {
        let emptied = Arc::get_mut(&mut recording)?;
        emptied.home = None;
        emptied.storage.clear();
        Some(recording)
    }
}
impl Drop for Recording {
    /// Returns the storage of a recording whose last holder let go of it. The callees drop
    /// before the return takes its lock, so their own returns nest no lock in it.
    fn drop(&mut self) {
        let Some(home) = self.home.take() else {
            return;
        };
        self.storage.clear();
        drop(home.give_storage(std::mem::take(&mut self.storage)));
    }
}

/// A recording called by another, as the caller keeps it.
#[derive(Clone)]
pub(crate) enum Callee {
    /// A called recording's command place, whose content a submission of the caller reads.
    Place(Place),
    /// A copied recording's content when it was copied.
    Content(Arc<Recording>),
}

/// What a recorded call of other recordings keeps of them.
#[derive(Clone, Copy, Debug)]
pub(crate) enum CallKind {
    /// `CallCommands`: the callees' spans, their command places.
    Call,
    /// `CopyCommands`: the callees' contents when the copy is recorded.
    Copy,
}

pub(crate) enum Position {
    /// Ordinary commands of this recording.
    Commands(Span),
    /// The record at this word of the recording, which the submission decodes
    /// (`sync::decode`): a sync, an event or a deferred bind.
    AtSubmit(u32),
    /// The plan of the recording's next callee.
    Call,
}
/// The records of a run of ordinary commands: words `start..end` of a recording, whose copied
/// data occupies bytes `data..data_end`.
#[derive(Clone, Copy)]
pub(crate) struct Span {
    pub(crate) start: u32,
    pub(crate) end: u32,
    pub(crate) data: u32,
    pub(crate) data_end: u32,
}
/// The command memory ranges a recording was charged; usually one.
type ChargedRanges = smallvec::SmallVec<[Range<u128>; 2]>;

/// `NVN_COMMAND_BUFFER_MEMORY_EVENT_OUT_OF_COMMAND_MEMORY`.
const OUT_OF_COMMAND_MEMORY: u64 = 0;
/// `NVN_COMMAND_BUFFER_MEMORY_EVENT_OUT_OF_CONTROL_MEMORY`.
const OUT_OF_CONTROL_MEMORY: u64 = 1;
/// The number of bytes requested from the control memory callback.
const CONTROL_MEMORY_REQUEST: u64 = 0x100;
/// The AAPCS64-aligned frame with the command buffer and caller's return address.
const CONTROL_CALLBACK_FRAME_SIZE: u64 = 16;
/// The command memory one command is charged, besides the data it copies: a host stand-in of
/// the order of the console's method words for commands whose encoding is unknown.
const COMMAND_CHARGE: u64 = 16;
/// The control memory every finished recording is charged: the console's 16-byte header and
/// 8-byte end record.
const RECORDING_CHARGE: u64 = 0x10 + 8;
/// The control memory of one span record, which describes a run of command words: charged for a
/// recording's own words and for each callee span a call copies. The console writes a span per
/// contiguous run, so one span for a recording's own words is at or under its count.
const SPAN_CHARGE: u64 = 0x18;
/// The control memory of the group header in front of span records, charged once for a
/// recording with any span: the console writes one per group of consecutive spans.
const GROUP_CHARGE: u64 = 8;
/// A finished recording holds at most this many times the bytes of its contents.
const MAX_HELD_PER_CONTENT: usize = 2;
/// The record words a command buffer's first growth makes room for.
const INITIAL_WORDS: usize = 1024;
/// The most finalized command buffers a thread keeps for the buffers it initializes next: games
/// initialize and finalize up to about 30 command buffers a frame, so 64 keeps every buffer of a
/// frame even when all of them finalize before the next frame initializes any. Each kept buffer
/// holds the storage of its largest recording.
const KEPT_BUFFERS: usize = 64;

thread_local! {
    /// Command buffers this thread finalized, emptied, whose vectors and returned storage hold
    /// the next buffers it initializes: games initialize and finalize their per-frame command
    /// buffers on one thread, and a new buffer would otherwise grow its storage from nothing.
    static FINALIZED: RefCell<Vec<CommandBuffer>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
struct Memory {
    size: u64,
    used: u64,
}
impl Memory {
    fn free(&self) -> u64 {
        self.size.saturating_sub(self.used)
    }
}

/// Command or control memory of a command buffer: the chunk the game added last, and the ranges
/// the current recording was charged in earlier chunks.
#[derive(Default)]
struct Chunks {
    /// The chunk's start in the address space of the recordings' index.
    address: u128,
    memory: Memory,
    /// Bytes already used in the chunk when the current recording began using it.
    recording_start: u64,
    written: Vec<Range<u128>>,
    /// Charges made while out of memory, taken from the memory the callback adds.
    owed: u64,
}
impl Chunks {
    /// Replaces the chunk with `size` bytes at `address` and charges what is owed to the
    /// current recording.
    fn add(&mut self, address: u128, size: u64) {
        self.finish_chunk();
        self.recording_start = 0;
        self.address = address;
        let used = std::mem::take(&mut self.owed);
        self.memory = Memory { size, used };
    }
    fn begin_recording(&mut self) {
        self.written.clear();
        self.recording_start = self.memory.used;
    }
    /// Whether the current recording was charged any of this memory.
    fn charged_any(&self) -> bool {
        !self.written.is_empty() || self.memory.used > self.recording_start
    }
    /// Accounts for the chunk's contribution to the recording before switching chunks or
    /// publishing it.
    fn finish_chunk(&mut self) {
        let end = self.memory.used;
        let start = std::mem::replace(&mut self.recording_start, end);
        if start < end {
            self.written
                .push(self.address + u128::from(start)..self.address + u128::from(end));
        }
    }
    /// The charged ranges and the total bytes charged, including reused bytes.
    fn charged(&mut self) -> (Option<Charged>, u64) {
        self.finish_chunk();
        let Some(first) = self.written.first() else {
            return (None, 0);
        };
        let place = first.start;
        // A game can add overlapping chunks during one recording. The lifetime index needs their
        // union in order to find overlapping recordings by either endpoint.
        if self.written.len() > 1 {
            self.written.sort_unstable_by_key(|range| range.start);
        }
        let mut charged = ChargedRanges::new();
        let mut bytes = 0u64;
        for range in self.written.drain(..) {
            bytes = bytes.wrapping_add((range.end - range.start) as u64);
            if let Some(last) = charged.last_mut()
                && range.start < last.end
            {
                last.end = last.end.max(range.end);
            } else {
                charged.push(range);
            }
        }
        (
            Some(Charged {
                ranges: charged,
                place,
            }),
            bytes,
        )
    }
    /// The chunks emptied, keeping the capacity of their ranges.
    fn emptied(&mut self) -> Self {
        let mut written = std::mem::take(&mut self.written);
        written.clear();
        Self {
            written,
            ..Self::default()
        }
    }
}

/// What the host keeps for a command buffer. Its vectors hold the current recording as it is
/// recorded, in the form its `Recording` holds when finished.
#[derive(Default)]
pub(crate) struct CommandBuffer {
    pub(crate) copy_strides: [u32; 2],
    pub(crate) storage: Storage,
    /// Where the current run of ordinary commands starts: its first word and data byte.
    span: (u32, u32),
    fences: usize,
    compaction: Compaction,
    /// The storage of the buffer's finished recordings that their last holders let go of.
    returned: Arc<Returned>,
    /// The sizes of the buffer's latest recordings.
    recent: Recent,
    /// The contents the buffer's last recording released, empty outside `publish_recording`.
    released: Vec<Arc<Recording>>,
    recording: bool,
    command: Chunks,
    control: Chunks,
    /// The base of this buffer's command memory added without a pool, assigned at first use.
    poolless_memory_base: Option<u128>,
    callback: u64,
    callback_data: u64,
    command_callback_disabled: bool,
    control_callback_disabled: bool,
}

/// The game's memory a recorded command is charged.
#[derive(Clone, Copy)]
enum MemoryKind {
    Command,
    Control,
}

impl CommandBuffer {
    /// The control memory ending the current recording takes: its header and end record, and
    /// the span record of its own words with the group header of its spans.
    fn end_charge(&self) -> u64 {
        let words = self.command.charged_any();
        let spans = words || !self.storage.callees.is_empty();
        RECORDING_CHARGE + u64::from(spans) * GROUP_CHARGE + u64::from(words) * SPAN_CHARGE
    }
    /// Reserves space before charging the bytes a command writes. On exhaustion the callback
    /// requests the reserve and the charge comes out of the chunk the game adds.
    fn charge(
        &mut self,
        kind: MemoryKind,
        (reserve, used): (u64, u64),
    ) -> Result<Option<OutOfMemory>> {
        let (callback, data) = (self.callback, self.callback_data);
        let (chunks, disabled, event) = match kind {
            MemoryKind::Command => (
                &mut self.command,
                self.command_callback_disabled,
                OUT_OF_COMMAND_MEMORY,
            ),
            MemoryKind::Control => (
                &mut self.control,
                self.control_callback_disabled,
                OUT_OF_CONTROL_MEMORY,
            ),
        };
        if chunks.memory.free() >= reserve {
            chunks.memory.used += used;
            return Ok(None);
        }
        if disabled || callback == 0 {
            return Err(match kind {
                MemoryKind::Command => command_memory_exhausted(),
                MemoryKind::Control => control_memory_exhausted(),
            });
        }
        chunks.owed += used;
        Ok(Some(OutOfMemory {
            callback,
            data,
            charge: reserve,
            event,
        }))
    }
    /// Makes room for the largest record, doubling the words the vector holds. Recordings
    /// reuse the room, so this runs while a buffer's storage first grows to the size of its
    /// recordings. Word positions stay within 32 bits.
    #[cold]
    #[inline(never)]
    fn grow(&mut self) -> Result {
        let words = self.storage.words.len().max(INITIAL_WORDS);
        if self.storage.words.len() + words > u32::MAX as usize {
            return Err(recording_capacity());
        }
        self.storage
            .words
            .try_reserve(words)
            .map_err(|_| recording_capacity())
    }
    /// A returned recording whose storage fits `contents`, or a new one. The largest returned
    /// storage leaves when it holds more than `bound` bytes.
    fn take_returned(&self, contents: &Contents, bound: usize) -> Arc<Recording> {
        let (taken, oversized) = self.returned.take(contents, bound);
        drop(oversized);
        taken.unwrap_or_else(|| Arc::new(Recording::default()))
    }
    /// The buffer emptied for another initialization, with its vectors' capacity and the
    /// storage its recordings return.
    fn emptied(mut self) -> Self {
        let mut emptied = Self {
            storage: std::mem::take(&mut self.storage),
            compaction: std::mem::take(&mut self.compaction),
            returned: std::mem::take(&mut self.returned),
            recent: self.recent,
            released: std::mem::take(&mut self.released),
            command: self.command.emptied(),
            control: self.control.emptied(),
            ..Self::default()
        };
        emptied.clear_recording();
        emptied
    }
    /// Empties the current recording, keeping its vectors' capacity.
    fn clear_recording(&mut self) {
        self.storage.clear();
        self.span = (0, 0);
        self.fences = 0;
        self.compaction.begin();
    }
    /// Places a command of `entry` whose fill copied `data` bytes from `data_start` on and
    /// added `callees` callees: the record of a command the executor runs, compacted where its
    /// role allows, and the plan position of a call or of a command decoded at submission.
    fn place(
        &mut self,
        entry: u16,
        recorded: &Recorded,
        (arguments, floats): (&[u64; ARGUMENTS], &[f32; FLOATS]),
        (data_start, data): (usize, u32),
        callees: usize,
    ) -> Result {
        match recorded.run {
            Run::NoEffect => self.storage.data.truncate(data_start),
            Run::State(_) => {
                let at = Placed {
                    position: self.storage.words.len() as u32,
                    data: data_start as u32,
                    epoch: 0,
                };
                record::write(
                    &mut self.storage.words,
                    entry,
                    recorded,
                    arguments,
                    floats,
                    data,
                );
                self.compaction.state(
                    recorded.compact,
                    &mut self.storage.words,
                    &mut self.storage.data,
                    at,
                );
            }
            Run::Gated(_) => {
                record::write(
                    &mut self.storage.words,
                    entry,
                    recorded,
                    arguments,
                    floats,
                    data,
                );
                // Draws and bound-target clears observe bound state without setting it.
                self.compaction.observe();
            }
            Run::Execute(_) | Run::Write(_) => {
                record::write(
                    &mut self.storage.words,
                    entry,
                    recorded,
                    arguments,
                    floats,
                    data,
                );
                self.compaction.reset();
            }
            Run::CallCommands => {
                self.compaction.reset();
                self.end_span()?;
                reserve_plan(&mut self.storage.plan, callees)?;
                self.storage
                    .plan
                    .extend((0..callees).map(|_| Position::Call));
                self.span = (
                    self.storage.words.len() as u32,
                    self.storage.data.len() as u32,
                );
            }
            Run::Deferred { .. }
            | Run::FenceSync
            | Run::WaitSync
            | Run::SignalEvent
            | Run::WaitEvent => {
                self.compaction.reset();
                self.end_span()?;
                if matches!(recorded.run, Run::FenceSync | Run::SignalEvent) {
                    self.fences += 1;
                }
                let position = self.storage.words.len() as u32;
                record::write(
                    &mut self.storage.words,
                    entry,
                    recorded,
                    arguments,
                    floats,
                    data,
                );
                reserve_plan(&mut self.storage.plan, 1)?;
                self.storage.plan.push(Position::AtSubmit(position));
                self.span = (
                    self.storage.words.len() as u32,
                    self.storage.data.len() as u32,
                );
            }
        }
        Ok(())
    }
    /// Ends the current run of ordinary commands, adding its plan position when it has any.
    fn end_span(&mut self) -> Result {
        let (start, data) = self.span;
        let end = self.storage.words.len() as u32;
        if start != end {
            let data_end = self.storage.data.len() as u32;
            reserve_plan(&mut self.storage.plan, 1)?;
            self.storage.plan.push(Position::Commands(Span {
                start,
                end,
                data,
                data_end,
            }));
        }
        Ok(())
    }
}

/// Plan positions grow independently of guest command memory, only when they do not fit.
#[inline]
fn reserve_plan(plan: &mut Vec<Position>, count: usize) -> Result {
    if plan.capacity() - plan.len() < count {
        grow_plan(plan, count)?;
    }
    Ok(())
}
#[cold]
#[inline(never)]
fn grow_plan(plan: &mut Vec<Position>, count: usize) -> Result {
    plan.try_reserve(count).map_err(|_| recording_capacity())
}

pub(crate) const ENTRIES: &[(&str, Entry)] = &[
    ("nvnCommandBufferInitialize", Entry::Call(initialize)),
    ("nvnCommandBufferFinalize", Entry::Call(finalize)),
    ("nvnCommandBufferSetDebugLabel", Entry::NOTHING),
    (
        "nvnCommandBufferSetRecordingMode",
        Entry::set(&[u32_at(RECORDING_MODE)]),
    ),
    (
        "nvnCommandBufferAddCommandMemory",
        Entry::Call(add_command_memory),
    ),
    (
        "nvnCommandBufferAddControlMemory",
        Entry::Call(add_control_memory),
    ),
    (
        "nvnCommandBufferGetCommandMemorySize",
        Entry::Call(|call| query(call, |buffer| buffer.command.memory.size)),
    ),
    (
        "nvnCommandBufferGetCommandMemoryUsed",
        Entry::Call(|call| query(call, |buffer| buffer.command.memory.used)),
    ),
    (
        "nvnCommandBufferGetCommandMemoryFree",
        Entry::Call(|call| query(call, |buffer| buffer.command.memory.free())),
    ),
    (
        "nvnCommandBufferGetControlMemorySize",
        Entry::Call(|call| query(call, |buffer| buffer.control.memory.size)),
    ),
    (
        "nvnCommandBufferGetControlMemoryUsed",
        Entry::Call(|call| query(call, |buffer| buffer.control.memory.used)),
    ),
    (
        "nvnCommandBufferGetControlMemoryFree",
        Entry::Call(|call| query(call, |buffer| buffer.control.memory.free())),
    ),
    (
        "nvnCommandBufferGetMemoryCallback",
        Entry::Call(|call| query(call, |buffer| buffer.callback)),
    ),
    (
        "nvnCommandBufferGetMemoryCallbackData",
        Entry::Call(|call| query(call, |buffer| buffer.callback_data)),
    ),
    (
        "nvnCommandBufferSetMemoryCallback",
        Entry::Call(|call| {
            let callback = guest::argument(call, 1);
            update(call, |buffer| buffer.callback = callback)
        }),
    ),
    (
        "nvnCommandBufferSetMemoryCallbackData",
        Entry::Call(|call| {
            let data = guest::argument(call, 1);
            update(call, |buffer| buffer.callback_data = data)
        }),
    ),
    (
        "nvnCommandBufferSetCommandMemoryCallbackEnabled",
        Entry::Call(|call| {
            let enabled = guest::argument(call, 1) as u8 != 0;
            update(call, |buffer| buffer.command_callback_disabled = !enabled)
        }),
    ),
    (
        "nvnCommandBufferSetControlMemoryCallbackEnabled",
        Entry::Call(|call| {
            let enabled = guest::argument(call, 1) as u8 != 0;
            update(call, |buffer| buffer.control_callback_disabled = !enabled)
        }),
    ),
    (
        "nvnCommandBufferSetConservativeRasterDilate",
        Entry::NOTHING,
    ),
    (
        "nvnCommandBufferBeginRecording",
        Entry::Call(begin_recording),
    ),
    ("nvnCommandBufferEndRecording", Entry::Call(end_recording)),
    (
        "nvnDeviceFinalizeCommandHandle",
        Entry::Call(finalize_handle),
    ),
    (
        "nvnCommandBufferIsRecording",
        Entry::Call(|call| query(call, |buffer| u64::from(buffer.recording))),
    ),
];

/// API 231 records its command encoding mode in the guest command buffer.
const RECORDING_MODE: u32 = 0x18;

/// `nvnCommandBufferInitialize(buffer, device)`.
fn initialize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let buffer = guest::argument(call, 0);
    if driver.release().family.control.isa() == jinnxd_shader::ShaderIsa::Ampere {
        guest::write_u32(call, buffer + u64::from(RECORDING_MODE), 0)?;
    }
    let id = driver.objects().command_buffers.insert(());
    let storage = FINALIZED.with_borrow_mut(Vec::pop).unwrap_or_default();
    driver.recording_objects.insert_buffer(id, storage);
    objects::store_id(call, buffer, id)?;
    guest::set_result(call, 1);
    Ok(())
}
/// `nvnCommandBufferFinalize(buffer)`. Its finished recordings stay: a game may submit a handle
/// after finalizing the command buffer that recorded it.
fn finalize(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let buffer = guest::argument(call, 0);
    let id = objects::load_id(call, buffer, "command buffer")?;
    let finalized = driver
        .recording_objects
        .remove_buffer(id)
        .ok_or_else(invalid_buffer)?;
    FINALIZED.with_borrow_mut(|kept| {
        if kept.len() < KEPT_BUFFERS {
            kept.push(finalized.emptied());
        }
    });
    let mut objects = driver.objects();
    objects.command_buffers.remove(id);
    drop(objects);
    objects::clear_id(call, buffer)
}

/// Runs `access` while this entry owns the command buffer in `x0`.
pub(crate) fn with_buffer<R>(
    call: &mut HostCall<'_>,
    access: impl FnOnce(&mut CommandBuffer) -> Result<R>,
) -> Result<R> {
    let driver = Driver::enter(call);
    let object = guest::argument(call, 0);
    let mut buffer = buffer_at(call, driver, object)?;
    access(&mut buffer)
}

fn buffer_at<'a>(
    call: &HostCall<'_>,
    driver: &'a Driver,
    object: u64,
) -> Result<objects::recording::Recorder<'a>> {
    let id = objects::load_id(call, object, "command buffer")?;
    driver
        .recording_objects
        .buffer(id)
        .ok_or_else(invalid_buffer)
}

#[cold]
fn invalid_buffer() -> HostCallFailed {
    log::error!(target: "Nvn", "command buffer is absent or in use by another entry");
    HostCallFailed
}

fn update(call: &mut HostCall<'_>, change: impl FnOnce(&mut CommandBuffer)) -> Result {
    with_buffer(call, |buffer| {
        change(buffer);
        Ok(())
    })
}
fn query(call: &mut HostCall<'_>, read: impl FnOnce(&CommandBuffer) -> u64) -> Result {
    let value = with_buffer(call, |buffer| Ok(read(buffer)))?;
    guest::set_result(call, value);
    Ok(())
}

/// `nvnCommandBufferAddCommandMemory(buffer, pool, offset, size)`.
fn add_command_memory(call: &mut HostCall<'_>) -> Result {
    let [object, pool, offset, size] = guest::arguments(call);
    let driver = Driver::enter(call);
    let pool_address = match pool {
        0 => None,
        _ => Some(memory::pool_address(call, pool)?),
    };
    let mut buffer = buffer_at(call, driver, object)?;
    let start = pool_address
        .unwrap_or(0)
        .checked_add(offset)
        .filter(|start| start.checked_add(size.max(buffer.command.owed)).is_some())
        .ok_or_else(|| {
            log::error!(target: "Nvn", "command memory range at offset {offset:#x} wraps");
            HostCallFailed
        })?;
    let base = if pool_address.is_some() {
        0
    } else if let Some(base) = buffer.poolless_memory_base {
        base
    } else {
        let (base, first) = driver
            .objects()
            .recordings
            .allocate_poolless_span()
            .ok_or_else(recording_capacity)?;
        if first {
            null_pool_seen(offset, size);
        }
        buffer.poolless_memory_base = Some(base);
        base
    };
    buffer.command.add(base + u128::from(start), size);
    Ok(())
}
#[cold]
fn null_pool_seen(offset: u64, size: u64) {
    log::warn!(
        target: "Nvn",
        "command memory added with a null pool at offset {offset:#x}, size {size:#x}: the \
         console's driver would not survive this call, so an earlier answer of this driver is \
         suspect"
    );
}
/// `nvnCommandBufferAddControlMemory(buffer, memory, size)`. Adding memory again ends no
/// recording charged to it; the recording charged over it does.
fn add_control_memory(call: &mut HostCall<'_>) -> Result {
    let [_, address, size] = guest::arguments(call);
    with_buffer(call, |buffer| {
        if address.checked_add(size).is_none() {
            log::error!(target: "Nvn", "control memory at {address:#x} + {size:#x} wraps");
            return Err(HostCallFailed);
        }
        buffer
            .control
            .add(recordings::control_memory_address(address), size);
        Ok(())
    })
}

/// `nvnCommandBufferBeginRecording(buffer)`; beginning inside a recording faults.
fn begin_recording(call: &mut HostCall<'_>) -> Result {
    with_buffer(call, |buffer| {
        if buffer.recording {
            log::error!(target: "Nvn", "a recording begins inside another");
            return Err(HostCallFailed);
        }
        buffer.clear_recording();
        buffer.command.begin_recording();
        buffer.control.begin_recording();
        buffer.recording = true;
        Ok(())
    })
}
/// `nvnCommandBufferEndRecording(buffer)`: the handle of the finished recording (`handle`).
fn end_recording(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let object = guest::argument(call, 0);
    let outcome = with_buffer(call, |buffer| {
        if buffer.control.memory.free() >= buffer.end_charge() {
            return Ok(EndRecording::Handle(publish_recording(buffer, driver)?));
        }
        if buffer.control_callback_disabled || buffer.callback == 0 {
            return Err(control_memory_exhausted());
        }
        Ok(EndRecording::Callback(OutOfMemory {
            callback: buffer.callback,
            data: buffer.callback_data,
            charge: CONTROL_MEMORY_REQUEST,
            event: OUT_OF_CONTROL_MEMORY,
        }))
    })?;
    match outcome {
        EndRecording::Callback(callback) => {
            begin_control_callback(call, object, driver.control_memory_return(), callback)
        }
        EndRecording::Handle(handle) => {
            guest::set_result(call, handle);
            Ok(())
        }
    }
}

enum EndRecording {
    Callback(OutOfMemory),
    Handle(u64),
}

#[cold]
fn begin_control_callback(
    call: &mut HostCall<'_>,
    object: u64,
    continuation: u64,
    callback: OutOfMemory,
) -> Result {
    let (frame, caller) = call.state(|state| {
        (
            state.registers.sp.wrapping_sub(CONTROL_CALLBACK_FRAME_SIZE),
            state.registers.x[30],
        )
    });
    guest::write_u64(call, frame, object)?;
    guest::write_u64(call, frame + size_of::<u64>() as u64, caller)?;
    call.state(|state| {
        state.registers.sp = frame;
        state.registers.x[30] = continuation;
    });
    invoke_callback(call, object, callback);
    Ok(())
}

/// Continues EndRecording after the game's control memory callback returns.
pub(crate) fn end_recording_after_control_callback(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let frame = call.state(|state| state.registers.sp);
    let object = guest::read_u64(call, frame)?;
    let caller = guest::read_u64(call, frame + size_of::<u64>() as u64)?;
    call.state(|state| {
        state.registers.x[0] = object;
        state.registers.x[30] = caller;
        state.registers.sp = frame + CONTROL_CALLBACK_FRAME_SIZE;
        state.pc = caller;
    });
    let handle = with_buffer(call, |buffer| {
        if buffer.control.memory.free() < buffer.end_charge() {
            return Err(control_memory_exhausted());
        }
        publish_recording(buffer, driver)
    })?;
    guest::set_result(call, handle);
    Ok(())
}

fn publish_recording(buffer: &mut CommandBuffer, driver: &Driver) -> Result<u64> {
    buffer.control.memory.used += buffer.end_charge();
    let recorded_nothing = buffer.storage.words.is_empty() && buffer.storage.plan.is_empty();
    let recording = match recorded_nothing && !buffer.command.charged_any() {
        true => None,
        false => Some(finish_recording(buffer)?),
    };
    let (control, control_used) = buffer.control.charged();
    let control = control.expect("a finished recording is charged control memory");
    let (command, command_used) = buffer.command.charged();
    let memory_used = super::queue::MemoryUsage {
        command: command_used,
        control: control_used,
    };
    buffer.recording = false;
    let mut objects = driver.objects();
    let (id, generation) = objects.recordings.insert(
        control,
        command,
        recording,
        memory_used,
        &driver.recording_objects.recordings,
        &mut buffer.released,
    );
    drop(objects);
    for released in buffer.released.drain(..) {
        if let Some(emptied) = Recording::emptied(released) {
            drop(buffer.returned.give(emptied));
        }
    }
    Ok(handle(id, generation))
}

/// A compaction slot key: the slot kind's tag in the top bits, the stage above the low word and
/// the slot's index or entry below it.
const KEY_TAG_SHIFT: u32 = 48;
const KEY_STAGE_SHIFT: u32 = 32;
/// Slot key tags for state compaction within a recording.
const KEY_SINGLE: u64 = 1 << KEY_TAG_SHIFT;
const KEY_BLEND: u64 = 2 << KEY_TAG_SHIFT;
const KEY_STENCIL: u64 = 3 << KEY_TAG_SHIFT;
const KEY_UNIFORM: u64 = 5 << KEY_TAG_SHIFT;
const KEY_STORAGE: u64 = 6 << KEY_TAG_SHIFT;
const KEY_VERTEX: u64 = 7 << KEY_TAG_SHIFT;
const KEY_SEPARATE_SAMPLER: u64 = 8 << KEY_TAG_SHIFT;
const KEY_TAG_MASK: u64 = 0xff << KEY_TAG_SHIFT;
const KEY_STAGE_MASK: u64 = 0xff << KEY_STAGE_SHIFT;
/// The stencil faces argument of a stencil setter: front, back, or both.
const STENCIL_FRONT: u64 = 1;
const STENCIL_BACK: u64 = 2;
const STENCIL_FRONT_AND_BACK: u64 = STENCIL_FRONT | STENCIL_BACK;
/// The bits of a blend state's first byte that select its color target.
const BLEND_TARGET_MASK: u8 = (COLOR_TARGETS - 1) as u8;
/// Bits of a stencil key that hold the setter's entry, above its faces.
const STENCIL_ENTRY_SHIFT: u32 = 8;

/// A state command's record in the current recording: its first word, its first data byte, and
/// the draw epoch it was set in.
#[derive(Clone, Copy)]
struct Placed {
    position: u32,
    data: u32,
    epoch: u32,
}
impl Placed {
    fn command<'a>(&self, words: &'a [u64]) -> &'a Command {
        Command::starting_at(words, self.position as usize)
    }
    fn data<'a>(&self, words: &[u64], data: &'a [u8]) -> &'a [u8] {
        let start = self.data as usize;
        &data[start..start + Header(words[self.position as usize]).data()]
    }
}

/// State compaction within a recording, as commands are recorded: a pure state command that
/// sets a slot to what it holds is discarded immediately, and one whose slot no draw, call or
/// other command observed since it was last set marks the earlier command dropped so finishing
/// the recording compacts it out. Only infallible fixed-slot setters participate; out-of-range
/// arguments bypass compaction so fault behaviour stays identical.
#[derive(Default)]
struct Compaction {
    /// Each slot's latest kept command.
    slots: FxHashMap<u64, Placed>,
    /// The latest kept program bind's stage mask and record, tracked outside `slots` so program
    /// changes do not scan the entire slot map.
    program: Option<(u32, Placed)>,
    /// Advances whenever a command may observe bound state.
    epoch: u32,
    /// Whether an earlier command in the current recording was marked dropped.
    dropped: bool,
}
impl Compaction {
    fn begin(&mut self) {
        if !self.slots.is_empty() {
            self.slots.clear();
        }
        self.program = None;
        self.epoch = 1;
        self.dropped = false;
    }
    /// A command observed the bound state.
    fn observe(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
    }
    /// A command observed the bound state and may have changed it in ways the slots do not
    /// follow.
    fn reset(&mut self) {
        if !self.slots.is_empty() {
            self.slots.clear();
        }
        self.program = None;
        self.observe();
    }
    /// Compacts the state command just recorded at `at`.
    fn state(&mut self, role: CompactRole, words: &mut Vec<u64>, data: &mut Vec<u8>, at: Placed) {
        let at = Placed {
            epoch: self.epoch,
            ..at
        };
        let command = at.command(words);
        match role {
            CompactRole::UniformMulti
            | CompactRole::StorageMulti
            | CompactRole::VertexMulti
            | CompactRole::SeparateSamplerMulti => {
                if !self.slots.is_empty() {
                    let (tag, mask) = multi_slot_tag(role, command);
                    self.slots.retain(|&key, _| key & mask != tag);
                }
            }
            // Untracked state commands, such as compute dispatches or constant pushes, may
            // observe bound state.
            CompactRole::None => self.reset(),
            CompactRole::Program => {
                let stages = command.argument(1) as u32;
                if let Some((previous_stages, previous)) = self.program
                    && previous_stages == stages
                    && same_command(words, data, previous, at)
                {
                    words.truncate(at.position as usize);
                    data.truncate(at.data as usize);
                    return;
                }
                self.program = Some((stages, at));
            }
            CompactRole::StencilFaces => {
                let Some(key) = compact_slot_key(role, command, at.data(words, data)) else {
                    self.reset();
                    return;
                };
                if let Some(&previous) = self.slots.get(&key) {
                    if same_command(words, data, previous, at) {
                        words.truncate(at.position as usize);
                        data.truncate(at.data as usize);
                        return;
                    }
                    if previous.epoch == self.epoch {
                        Header::drop_command(&mut words[previous.position as usize]);
                        self.dropped = true;
                        self.slots.insert(key, at);
                        return;
                    }
                }
                let prefix = key & !STENCIL_FRONT_AND_BACK;
                let faces = key & STENCIL_FRONT_AND_BACK;
                if faces == STENCIL_FRONT_AND_BACK {
                    self.slots.remove(&(prefix | STENCIL_FRONT));
                    self.slots.remove(&(prefix | STENCIL_BACK));
                } else if faces == STENCIL_FRONT || faces == STENCIL_BACK {
                    self.slots.remove(&(prefix | STENCIL_FRONT_AND_BACK));
                }
                self.slots.insert(key, at);
            }
            _ => {
                let Some(key) = compact_slot_key(role, command, at.data(words, data)) else {
                    self.reset();
                    return;
                };
                match self.slots.entry(key) {
                    std::collections::hash_map::Entry::Occupied(mut entry) => {
                        let previous = *entry.get();
                        if same_command(words, data, previous, at) {
                            words.truncate(at.position as usize);
                            data.truncate(at.data as usize);
                            return;
                        }
                        if previous.epoch == self.epoch {
                            // Overwritten before any command observed it.
                            Header::drop_command(&mut words[previous.position as usize]);
                            self.dropped = true;
                        }
                        entry.insert(at);
                    }
                    std::collections::hash_map::Entry::Vacant(entry) => {
                        entry.insert(at);
                    }
                }
            }
        }
    }
}

/// Whether the records at `a` and `b` are the same command with the same data.
fn same_command(words: &[u64], data: &[u8], a: Placed, b: Placed) -> bool {
    let (a_start, b_start) = (a.position as usize, b.position as usize);
    let header = Header(words[a_start]);
    if header != Header(words[b_start]) {
        return false;
    }
    let length = header.words();
    words[a_start..a_start + length] == words[b_start..b_start + length]
        && a.data(words, data) == b.data(words, data)
}

fn compact_slot_key(role: CompactRole, command: &Command, data: &[u8]) -> Option<u64> {
    match role {
        CompactRole::SingleSlot => Some(KEY_SINGLE | u64::from(command.entry())),
        CompactRole::BlendTarget => (data.len() == super::state::blend::SIZE)
            .then(|| KEY_BLEND | u64::from(data[0] & BLEND_TARGET_MASK)),
        CompactRole::StencilFaces => {
            let faces = command.argument(0);
            (faces <= STENCIL_FRONT_AND_BACK)
                .then(|| KEY_STENCIL | (u64::from(command.entry()) << STENCIL_ENTRY_SHIFT) | faces)
        }
        CompactRole::UniformSingle => {
            let [stage, index] = command.arguments();
            (stage < STAGES as u64 && index < UNIFORM_BINDINGS as u64)
                .then_some(KEY_UNIFORM | (stage << KEY_STAGE_SHIFT) | index)
        }
        CompactRole::StorageSingle => {
            let [stage, index] = command.arguments();
            (stage < STAGES as u64 && index < STORAGE_BINDINGS as u64)
                .then_some(KEY_STORAGE | (stage << KEY_STAGE_SHIFT) | index)
        }
        CompactRole::VertexSingle => {
            let index = command.argument(0);
            (index < VERTEX_STREAMS as u64).then_some(KEY_VERTEX | index)
        }
        CompactRole::SeparateSamplerSingle => {
            let [stage, index] = command.arguments();
            (stage < STAGES as u64 && index < SEPARATE_SAMPLER_BINDINGS as u64)
                .then_some(KEY_SEPARATE_SAMPLER | (stage << KEY_STAGE_SHIFT) | index)
        }
        _ => None,
    }
}

/// The slot key tag of the slots a multi-slot bind sets, and the key bits that hold it: every
/// slot of its kind and stage, or every vertex stream.
fn multi_slot_tag(role: CompactRole, command: &Command) -> (u64, u64) {
    let kind = match role {
        CompactRole::UniformMulti => KEY_UNIFORM,
        CompactRole::StorageMulti => KEY_STORAGE,
        CompactRole::SeparateSamplerMulti => KEY_SEPARATE_SAMPLER,
        CompactRole::VertexMulti => return (KEY_VERTEX, KEY_TAG_MASK),
        _ => unreachable!("only multi-slot binds set several slots"),
    };
    let stage = (command.argument(0) << KEY_STAGE_SHIFT) & KEY_STAGE_MASK;
    (kind | stage, KEY_TAG_MASK | KEY_STAGE_MASK)
}

/// Strips commands marked dropped by compaction from `storage`, shifting kept words and data
/// in place and rewriting plan spans and submission-decoded word offsets so finished recordings
/// contain no dropped records.
fn compact_dropped(storage: &mut Storage) {
    let mut write_word = 0usize;
    let mut write_data = 0usize;
    let mut write_plan = 0usize;
    for read_plan in 0..storage.plan.len() {
        match storage.plan[read_plan] {
            Position::Commands(span) => {
                let span_write_word = write_word;
                let span_write_data = write_data;
                let mut read_word = span.start as usize;
                let mut read_data = span.data as usize;
                let span_end = span.end as usize;
                while read_word < span_end {
                    let header = Header(storage.words[read_word]);
                    let word_len = header.words();
                    let data_len = header.data();
                    if !header.dropped() {
                        if write_word != read_word {
                            storage
                                .words
                                .copy_within(read_word..read_word + word_len, write_word);
                        }
                        if data_len != 0 && write_data != read_data {
                            storage
                                .data
                                .copy_within(read_data..read_data + data_len, write_data);
                        }
                        write_word += word_len;
                        write_data += data_len;
                    }
                    read_word += word_len;
                    read_data += data_len;
                }
                debug_assert_eq!(read_data, span.data_end as usize);
                if write_word > span_write_word {
                    storage.plan[write_plan] = Position::Commands(Span {
                        start: span_write_word as u32,
                        end: write_word as u32,
                        data: span_write_data as u32,
                        data_end: write_data as u32,
                    });
                    write_plan += 1;
                }
            }
            Position::AtSubmit(position) => {
                let read_word = position as usize;
                let header = Header(storage.words[read_word]);
                let word_len = header.words();
                // Commands decoded at submission copy no data: deferred binds read their arrays
                // at submission, and sync and event commands take arguments only.
                debug_assert!(!header.dropped() && header.data() == 0);
                if write_word != read_word {
                    storage
                        .words
                        .copy_within(read_word..read_word + word_len, write_word);
                }
                storage.plan[write_plan] = Position::AtSubmit(write_word as u32);
                write_word += word_len;
                write_plan += 1;
            }
            Position::Call => {
                storage.plan[write_plan] = Position::Call;
                write_plan += 1;
            }
        }
    }
    storage.plan.truncate(write_plan);
    storage.words.truncate(write_word);
    storage.data.truncate(write_data);
}

/// The finished recording of `buffer`. The buffer's vectors are handed over when they hold at
/// most `MAX_HELD_PER_CONTENT` times their contents, the buffer taking a returned storage that
/// fits them, or new storage of their size, for its next recording. Otherwise the contents are
/// copied into such a storage, and the buffer keeps its vectors while they fit one of its
/// latest recordings.
fn finish_recording(buffer: &mut CommandBuffer) -> Result<Arc<Recording>> {
    buffer.end_span()?;
    if buffer.compaction.dropped {
        compact_dropped(&mut buffer.storage);
    }
    let contents = buffer.storage.contents();
    let bound = buffer.recent.note(contents.bytes()) * MAX_HELD_PER_CONTENT;
    let held = buffer.storage.held();
    let mut finished = buffer.take_returned(&contents, bound);
    let recording =
        Arc::get_mut(&mut finished).expect("a returned recording is held by nothing else");
    if held <= contents.bytes() * MAX_HELD_PER_CONTENT {
        std::mem::swap(&mut recording.storage, &mut buffer.storage);
        if !buffer.storage.holds(&contents) {
            buffer.storage.reserve(&contents)?;
        }
    } else {
        copy_contents(&mut buffer.storage, &mut recording.storage, &contents)?;
        if held > bound {
            shed_storage(buffer, &contents, bound)?;
        }
    }
    recording.fences = buffer.fences;
    recording.home = Some(buffer.returned.clone());
    buffer.clear_recording();
    Ok(finished)
}
/// Replaces the vectors of `buffer`, which hold more than `bound` bytes, twice its largest
/// latest recording, with storage for `contents`.
#[cold]
#[inline(never)]
fn shed_storage(buffer: &mut CommandBuffer, contents: &Contents, bound: usize) -> Result {
    let mut taken = buffer.take_returned(contents, bound);
    let taken = Arc::get_mut(&mut taken).expect("a returned recording is held by nothing else");
    std::mem::swap(&mut buffer.storage, &mut taken.storage);
    if !buffer.storage.holds(contents) {
        buffer.storage.reserve(contents)?;
    }
    Ok(())
}
/// Copies `contents`, the current recording in `from`, into `to`, whose vectors are empty.
#[cold]
#[inline(never)]
fn copy_contents(from: &mut Storage, to: &mut Storage, contents: &Contents) -> Result {
    to.reserve(contents)?;
    to.words.extend_from_slice(&from.words);
    to.data.extend_from_slice(&from.data);
    to.plan.append(&mut from.plan);
    to.callees.append(&mut from.callees);
    Ok(())
}

/// The game's memory callback, which a recording entry calls in its place when command or
/// control memory runs out.
pub(crate) struct OutOfMemory {
    callback: u64,
    data: u64,
    charge: u64,
    /// The memory event passed to the callback.
    event: u64,
}

/// The recording buffer owned by this call, ready to accept another command.
fn recording<'a>(
    call: &HostCall<'_>,
    driver: &'a Driver,
    object: u64,
) -> Result<objects::recording::Recorder<'a>> {
    let buffer = buffer_at(call, driver, object)?;
    if buffer.command.owed != 0 || buffer.control.owed != 0 {
        return Err(callback_added_no_memory());
    }
    if !buffer.recording {
        return Err(outside_recording());
    }
    Ok(buffer)
}

/// Charges a command whose device effect is absent, leaving no host command to replay.
pub(crate) fn charge_only(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let [object, first] = guest::arguments(call);
    let charge = driver.recorded(call.data() as usize).charge;
    let (kind, bytes) = reservation(charge, first, 0, 0);
    let out = recording(call, driver, object)?.charge(kind, bytes)?;
    call_back(call, object, out);
    Ok(())
}

/// Appends a command to command buffer `object` and charges its command memory, or for a call
/// its control memory; `fill` appends the bytes the command copies and the recordings it calls.
/// The callback is returned when the memory runs out.
pub(crate) fn append(
    call: &mut HostCall<'_>,
    driver: &Driver,
    object: u64,
    entry: u16,
    arguments: [u64; ARGUMENTS],
    floats: [f32; FLOATS],
    fill: impl FnOnce(&mut HostCall<'_>, &mut CommandBuffer) -> Result,
) -> Result<Option<OutOfMemory>> {
    let mut recorder = recording(call, driver, object)?;
    let buffer = &mut *recorder;
    if buffer.storage.words.capacity() - buffer.storage.words.len() < MAX_RECORD_WORDS {
        buffer.grow()?;
    }
    let (start, called) = (buffer.storage.data.len(), buffer.storage.callees.len());
    if let Err(error) = fill(call, buffer) {
        buffer.storage.data.truncate(start);
        buffer.storage.callees.truncate(called);
        return Err(error);
    }
    let copied = buffer.storage.data.len() - start;
    let callees = buffer.storage.callees.len() - called;
    let recorded = driver.recorded(usize::from(entry));
    buffer.place(
        entry,
        recorded,
        (&arguments, &floats),
        (start, copied as u32),
        callees,
    )?;
    let (kind, bytes) = reservation(recorded.charge, arguments[0], copied as u64, callees as u64);
    buffer.charge(kind, bytes)
}

fn reservation(charge: Charge, first: u64, copied: u64, callees: u64) -> (MemoryKind, (u64, u64)) {
    let used = match charge {
        Charge::Provisional => COMMAND_CHARGE + copied.next_multiple_of(8),
        Charge::Command(fixed) => fixed + copied,
        Charge::Fixed(bytes) => bytes,
        Charge::Texture { bound, unbound } => {
            return (
                MemoryKind::Command,
                (bound, if first == 0 { unbound } else { bound }),
            );
        }
        Charge::Calls => {
            let used = SPAN_CHARGE * callees;
            return (MemoryKind::Control, (used, used));
        }
    };
    (MemoryKind::Command, (used, used))
}
#[cold]
fn command_memory_exhausted() -> HostCallFailed {
    log::error!(target: "Nvn", "command memory runs out without a memory callback");
    HostCallFailed
}
#[cold]
fn control_memory_exhausted() -> HostCallFailed {
    log::error!(target: "Nvn", "a recording ends without enough control memory");
    HostCallFailed
}
#[cold]
fn outside_recording() -> HostCallFailed {
    log::error!(target: "Nvn", "command recorded outside a recording");
    HostCallFailed
}
#[cold]
pub(super) fn recording_capacity() -> HostCallFailed {
    log::error!(target: "Nvn", "recording exceeds host storage capacity");
    HostCallFailed
}
#[cold]
fn callback_added_no_memory() -> HostCallFailed {
    log::error!(target: "Nvn", "out-of-memory callback returned without adding memory");
    HostCallFailed
}

/// Grows call references independently of guest command memory, only when they do not fit.
#[cold]
#[inline(never)]
pub(crate) fn reserve_calls(calls: &mut Vec<Callee>, count: usize) -> Result {
    calls.try_reserve(count).map_err(|_| recording_capacity())
}

/// A command handle: its control place's id plus one in the low word, and the generation in the
/// high word, which tells the handles of a place from those of a place given its id next.
fn handle(id: u32, generation: u32) -> u64 {
    u64::from(generation) << u32::BITS | u64::from(id + 1)
}
/// The arena id a command handle names.
fn handle_id(handle: u64) -> Option<u32> {
    (handle as u32).checked_sub(1)
}
/// The generation a command handle carries.
fn handle_generation(handle: u64) -> u32 {
    (handle >> u32::BITS) as u32
}

/// `nvnDeviceFinalizeCommandHandle(device, handle)` ends the handle's control place.
fn finalize_handle(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let handle = guest::argument(call, 1);
    if let Some(id) = handle_id(handle) {
        let mut released = Vec::new();
        driver.objects().recordings.finalize(
            id,
            handle_generation(handle),
            &driver.recording_objects.recordings,
            &mut released,
        );
    }
    Ok(())
}

/// What a handle names and its control place id, without entering the object arena. A handle
/// whose control place has ended names nothing, even once a later place has its id.
fn named<'a>(admitted: &'a Admitted<'_>, handle: u64) -> Result<(u32, &'a recordings::Handle)> {
    let id = handle_id(handle).ok_or_else(invalid_recording)?;
    let handle = admitted
        .named(id, handle_generation(handle))
        .ok_or_else(invalid_recording)?;
    Ok((id, handle))
}
/// The content at `place` now.
fn content_at(admitted: &Admitted<'_>, place: Place) -> Result<Arc<Recording>> {
    admitted.content(place).cloned().ok_or_else(ended_place)
}

/// Appends what a recorded call keeps of the recording `handle` names to `calls`: for a call its
/// command place, or the callees of a recording without words; for a copy the contents there now.
pub(crate) fn add_callees(
    admitted: &Admitted<'_>,
    handle: u64,
    kind: CallKind,
    calls: &mut Vec<Callee>,
) -> Result {
    let callees = match &named(admitted, handle)?.1.content {
        Content::Empty => return Ok(()),
        Content::CommandPlace(place) => {
            let content = admitted.content(*place).ok_or_else(ended_place)?;
            let callee = match kind {
                CallKind::Call => Callee::Place(*place),
                CallKind::Copy => Callee::Content(content.clone()),
            };
            return push_callee(calls, callee);
        }
        Content::Recording(content) => &content.recording().storage.callees,
    };
    for callee in callees {
        let callee = match (kind, callee) {
            (CallKind::Copy, Callee::Place(place)) => {
                Callee::Content(content_at(admitted, *place)?)
            }
            _ => callee.clone(),
        };
        push_callee(calls, callee)?;
    }
    Ok(())
}
fn push_callee(calls: &mut Vec<Callee>, callee: Callee) -> Result {
    if calls.len() == calls.capacity() {
        reserve_calls(calls, 1)?;
    }
    calls.push(callee);
    Ok(())
}

/// The deepest nesting of calls a submission follows. The console has no nesting, as a call
/// copies the callee's records; here a called content runs its own calls, and a deeper walk is
/// a cycle of command places calling each other.
pub(crate) const MAX_CALL_DEPTH: usize = 64;

#[cold]
fn invalid_recording() -> HostCallFailed {
    log::error!(target: "Nvn", "command handle names no recording");
    HostCallFailed
}
#[cold]
pub(crate) fn ended_place() -> HostCallFailed {
    log::error!(target: "Nvn", "a called recording's command memory was written over");
    HostCallFailed
}

/// Ends the call of a recording entry on command buffer `object` by calling the game's memory
/// callback in its place, which returns to the game's caller: recording entries return nothing,
/// and the callback preserves what AAPCS64 requires of any callee.
pub(crate) fn call_back(call: &mut HostCall<'_>, object: u64, out: Option<OutOfMemory>) {
    if let Some(out) = out {
        invoke_callback(call, object, out);
    }
}

fn invoke_callback(call: &mut HostCall<'_>, object: u64, out: OutOfMemory) {
    call.state(|state| {
        state.registers.x[0] = object;
        state.registers.x[1] = out.event;
        state.registers.x[2] = out.charge;
        state.registers.x[3] = out.data;
        state.pc = out.callback;
    });
}
