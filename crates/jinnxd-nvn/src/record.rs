//! Recording commands, which every command group shares. A recorded command is the entry and its
//! arguments as the game passed them, with the objects they point to resolved to arena ids and
//! the data they point to copied, so the game may reuse its memory once the entry returns. Each
//! group's entries describe how they record (`Recorded`) and how the executor runs them (`Run`).
use super::{
    commands,
    entries::Driver,
    executor::{DrawCommand, Executor, StateCommand},
    guest::{self, Result},
    objects, program, texture,
    unsupported::unsupported,
};
use jinnxd_cpu::guest::{HostCall, HostCallFailed, HostFunctionCall};
use jinnxd_gpu::{HostDriverContext, HostDriverError};

/// The integer arguments after the command buffer, and the first four floating-point ones.
pub(crate) const ARGUMENTS: usize = 7;
pub(crate) const FLOATS: usize = 4;

/// Data an argument points to: a fixed length, `count` items where argument `count` holds the
/// count, or the value of the texture or program object it points to (`texture::write_record`,
/// `program::write_record`). A null pointer copies zeros.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Length {
    Fixed(u32),
    Counted {
        count: usize,
        size: u32,
    },
    /// A graphics push's data, of which the console's driver sends at most 0x100 bytes.
    GraphicsPushConstants,
    /// A compute push's data. More than one push block faults.
    ComputePushConstants,
    /// Up to sixteen four-byte entries. A null pointer disables the palette.
    RatePalette,
    Texture,
    Program,
    /// Command handles, counted by argument 1, whose recordings the recording calls or copies.
    Commands(commands::CallKind),
}
/// An argument that points to a pool, which the command names by arena id: the executor reads
/// the pool's registrations when it runs the command, as the GPU reads a pool's descriptors.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Object {
    TexturePool,
    SamplerPool,
}
/// How the executor runs a recorded command: a group's function over the executor's state, or
/// the recordings a `CallCommands` or `CopyCommands` names, which the executor runs in place.
/// The variant of an ordinary command says what the executor does around it.
#[derive(Clone, Copy)]
pub(crate) enum Run {
    /// A command that ends an evaluated render condition before it runs. The executor sends
    /// the binds it deferred after it.
    Execute(Execute),
    /// A draw or bound-target clear that can share an evaluated condition. The executor ends
    /// the condition after it when its resolved writes overlap the condition's operands, and
    /// sends the binds it deferred.
    Gated(Dispatch<DrawCommand>),
    /// A command that keeps render enable and writes or resolves pool or image memory: a
    /// buffer update, copy or clear, a dispatch, a report, or a state update that resolves
    /// images. The executor runs it as a `Gated` command.
    Write(Execute),
    /// A state update that keeps render enable and resolves no pool or image memory, so it
    /// writes nothing and defers no bind. The executor runs it without render-condition or
    /// deferred-bind handling; a state update that manages render enable ends the condition
    /// itself.
    State(Dispatch<StateCommand>),
    /// A command with no host rendering effect, which is charged and not recorded.
    NoEffect,
    CallCommands,
    /// A bind whose array the console's queue reads when it runs the recording, during
    /// `nvnQueueSubmitCommands` on the submitting thread: argument 3 points to argument 2's
    /// count of `item_bytes`-byte items. The recording keeps only the pointer; the submission
    /// copies the array, and `execute` runs with those bytes as the command's data, as a
    /// `State` command.
    Deferred {
        item_bytes: u32,
        execute: Execute,
    },
    FenceSync,
    WaitSync,
    SignalEvent,
    WaitEvent,
}
impl Run {
    /// Whether the command is a wait or an event release, which its queue's submitted sync count
    /// orders. Decoding at submission adds only these commands to a batch's waits and releases.
    pub(crate) fn orders_queue(self) -> bool {
        matches!(self, Self::WaitSync | Self::SignalEvent | Self::WaitEvent)
    }
}
/// How the executor reaches a command's group function: through its pointer, or by the command
/// its dispatch names, which calls the group function directly in the executor's command walk.
#[derive(Clone, Copy)]
pub(crate) enum Dispatch<Direct> {
    Call(Execute),
    Direct(Direct),
}
/// A group's execution of one recorded command, with the command's copied data.
pub(crate) type Execute = fn(
    &mut Executor,
    &Command,
    &[u8],
    &mut HostDriverContext<'_>,
) -> std::result::Result<(), HostDriverError>;
/// The execution of a command with no effect on the host's rendering.
pub(crate) const NO_EFFECT: Run = Run::NoEffect;

/// The game's memory a recorded command is charged.
#[derive(Clone, Copy)]
pub(crate) enum Charge {
    /// Command memory: the provisional charge of a command and the data it copies.
    Provisional,
    /// Command memory: these fixed bytes before the copied payload.
    Command(u64),
    /// Command memory: these bytes include any payload.
    Fixed(u64),
    /// A texture bind reserves the longer form before inspecting the texture pointer.
    Texture { bound: u64, unbound: u64 },
    /// Control memory for each recording the command calls: a call copies the callee's control
    /// records and writes no command words.
    Calls,
}

/// How recording may compact a pure-state command (`commands::Compaction`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompactRole {
    None,
    SingleSlot,
    BlendTarget,
    StencilFaces,
    Program,
    UniformSingle,
    UniformMulti,
    StorageSingle,
    StorageMulti,
    VertexSingle,
    VertexMulti,
    SeparateSamplerSingle,
    SeparateSamplerMulti,
}

/// How an entry records its command and how the executor runs it. An entry is recorded only
/// with a run, so a command the executor cannot run is never recorded: its entry stays
/// unimplemented and the game's call faults.
pub(crate) struct Recorded {
    pub(crate) charge: Charge,
    /// Pointer arguments whose data the command copies, in order.
    pub(crate) data: &'static [(usize, Length)],
    /// Pointer arguments the command resolves to pools; null resolves to `NONE`.
    pub(crate) objects: &'static [(usize, Object)],
    /// The entry's own recording body, for a command whose data `data` cannot describe; it
    /// appends the command itself (`commands::append`).
    pub(crate) body: Option<HostFunctionCall>,
    pub(crate) run: Run,
    /// How recording may compact the command.
    pub(crate) compact: CompactRole,
    /// How many of the integer arguments after the command buffer, and of the floats, the
    /// command records: those its execution and its decoding at submission read.
    pub(crate) arguments: u8,
    pub(crate) floats: u8,
}
impl Recorded {
    /// A command without pointed data.
    pub(crate) const fn plain(run: Run) -> Self {
        Self::with(&[], run)
    }
    /// A command that copies the data of these pointer arguments.
    pub(crate) const fn with(data: &'static [(usize, Length)], run: Run) -> Self {
        Self {
            charge: Charge::Provisional,
            data,
            objects: &[],
            body: None,
            run,
            compact: CompactRole::None,
            arguments: ARGUMENTS as u8,
            floats: FLOATS as u8,
        }
    }
    /// A command that resolves these pointer arguments to pools.
    pub(crate) const fn resolving(objects: &'static [(usize, Object)], run: Run) -> Self {
        Self {
            charge: Charge::Provisional,
            data: &[],
            objects,
            body: None,
            run,
            compact: CompactRole::None,
            arguments: ARGUMENTS as u8,
            floats: FLOATS as u8,
        }
    }
    /// The command compacts as `role` when a recording is finished.
    pub(crate) const fn compacting(self, role: CompactRole) -> Self {
        Self {
            compact: role,
            ..self
        }
    }
    /// A command its entry's own body records.
    pub(crate) const fn by(body: HostFunctionCall, run: Run) -> Self {
        Self {
            charge: Charge::Provisional,
            data: &[],
            objects: &[],
            body: Some(body),
            run,
            compact: CompactRole::None,
            arguments: ARGUMENTS as u8,
            floats: FLOATS as u8,
        }
    }
    /// The command records its first `arguments` integer arguments and `floats` floats.
    pub(crate) const fn taking(self, arguments: u8, floats: u8) -> Self {
        assert!(arguments as usize <= ARGUMENTS && floats as usize <= FLOATS);
        Self {
            arguments,
            floats,
            ..self
        }
    }
}
/// The id a null object argument resolves to.
pub(crate) const NONE: u64 = u64::MAX;
/// More items than one command takes.
pub(crate) const MAX_ITEMS: u64 = 1024;
/// The most push data the console's driver sends for one graphics push.
const GRAPHICS_PUSH_BYTES: u32 = 0x100;

/// A recorded command as the executor reads it: its header word, the arguments its entry
/// records, then its floats two to a word. Its words lie in its recording's word stream; its
/// copied data lies in the recording's data at the offset the data lengths of the records
/// before it add up to.
#[repr(transparent)]
pub(crate) struct Command([u64]);
impl Command {
    /// The command whose record starts at word `position` of `words`, a recording's word
    /// stream.
    pub(crate) fn starting_at(words: &[u64], position: usize) -> &Self {
        Self::record(&words[position..position + Header(words[position]).words()])
    }
    /// The command whose record is `words`, its header's `Header::words` words.
    pub(crate) fn record(words: &[u64]) -> &Self {
        // SAFETY: `Command` is a transparent wrapper of `[u64]`, so the pointer cast keeps the
        // slice's layout, length and lifetime.
        unsafe { &*(std::ptr::from_ref(words) as *const Self) }
    }
    fn header(&self) -> Header {
        Header(self.0[0])
    }
    pub(crate) fn entry(&self) -> u16 {
        self.header().entry()
    }
    /// The first `N` recorded arguments. A command records the arguments its entry's
    /// `Recorded::taking` names; reading more is a defect of the driver, which reads other
    /// words of the record or panics.
    pub(crate) fn arguments<const N: usize>(&self) -> [u64; N] {
        debug_assert!(N <= self.header().arguments());
        self.0[1..1 + N].try_into().unwrap()
    }
    pub(crate) fn argument(&self, index: usize) -> u64 {
        debug_assert!(index < self.header().arguments());
        self.0[1 + index]
    }
    pub(crate) fn float(&self, index: usize) -> f32 {
        let header = self.header();
        debug_assert!(index < header.floats());
        let word = self.0[1 + header.arguments() + index / 2];
        f32::from_bits((word >> (index % 2 * 32)) as u32)
    }
    /// The first `N` recorded floats; see `arguments`.
    pub(crate) fn floats<const N: usize>(&self) -> [f32; N] {
        let header = self.header();
        debug_assert!(N <= header.floats());
        std::array::from_fn(|index| self.float(index))
    }
}

/// The first word of a recorded command: its entry, how many arguments and floats follow,
/// whether finishing the recording dropped it, and the length of its copied data.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header(pub(crate) u64);
const ENTRY_MASK: u64 = 0xffff;
const ARGUMENTS_SHIFT: u32 = 16;
const FLOATS_SHIFT: u32 = 20;
const COUNT_MASK: u64 = 0xf;
/// Set in the header of a command that compaction dropped: the executor skips it.
const DROPPED: u64 = 1 << 24;
const DATA_SHIFT: u32 = 32;
impl Header {
    fn new(entry: u16, arguments: u8, floats: u8, data: u32) -> Self {
        Self(
            u64::from(entry)
                | u64::from(arguments) << ARGUMENTS_SHIFT
                | u64::from(floats) << FLOATS_SHIFT
                | u64::from(data) << DATA_SHIFT,
        )
    }
    pub(crate) fn entry(self) -> u16 {
        (self.0 & ENTRY_MASK) as u16
    }
    fn arguments(self) -> usize {
        (self.0 >> ARGUMENTS_SHIFT & COUNT_MASK) as usize
    }
    fn floats(self) -> usize {
        (self.0 >> FLOATS_SHIFT & COUNT_MASK) as usize
    }
    /// The words of the record, the header included.
    pub(crate) fn words(self) -> usize {
        1 + self.arguments() + self.floats().div_ceil(2)
    }
    /// The bytes of the command's copied data.
    pub(crate) fn data(self) -> usize {
        (self.0 >> DATA_SHIFT) as usize
    }
    pub(crate) fn dropped(self) -> bool {
        self.0 & DROPPED != 0
    }
    pub(crate) fn drop_command(word: &mut u64) {
        *word |= DROPPED;
    }
}
/// The most words one record takes.
pub(crate) const MAX_RECORD_WORDS: usize = 1 + ARGUMENTS + FLOATS.div_ceil(2);

/// Writes the record of a command of `entry` with `data` bytes of copied data to `words`, whose
/// capacity holds `MAX_RECORD_WORDS` more.
pub(crate) fn write(
    words: &mut Vec<u64>,
    entry: u16,
    recorded: &Recorded,
    arguments: &[u64; ARGUMENTS],
    floats: &[f32; FLOATS],
    data: u32,
) {
    let header = Header::new(entry, recorded.arguments, recorded.floats, data);
    words.push(header.0);
    words.extend_from_slice(&arguments[..usize::from(recorded.arguments)]);
    for pair in floats[..usize::from(recorded.floats)].chunks(2) {
        let high = pair
            .get(1)
            .map_or(0, |float| u64::from(float.to_bits()) << 32);
        words.push(u64::from(pair[0].to_bits()) | high);
    }
}

/// Records the command described by the calling entry.
pub(crate) fn record(call: &mut HostCall<'_>) -> Result {
    let driver = Driver::enter(call);
    let recorded = driver.recorded(call.data() as usize);
    let all: [u64; ARGUMENTS + 1] = guest::arguments(call);
    let mut arguments: [u64; ARGUMENTS] = std::array::from_fn(|index| all[index + 1]);
    let floats = match recorded.floats {
        0 => [0.0; FLOATS],
        _ => std::array::from_fn(|index| guest::float_argument(call, index)),
    };
    for &(argument, object) in recorded.objects {
        arguments[argument - 1] = resolve(call, all[argument], object)?;
    }
    let entry = call.data() as u16;
    let out = commands::append(
        call,
        driver,
        all[0],
        entry,
        arguments,
        floats,
        |call, buffer| {
            let (data, calls) = (&mut buffer.storage.data, &mut buffer.storage.callees);
            for &(argument, length) in recorded.data {
                let address = all[argument];
                let length = match length {
                    Length::Fixed(length) => u64::from(length),
                    Length::Counted { count, size } => {
                        let count = all[count];
                        if count > MAX_ITEMS {
                            return Err(too_many_items());
                        }
                        count * u64::from(size)
                    }
                    Length::RatePalette => {
                        if address == 0 {
                            0
                        } else {
                            u64::from((all[2] as i32).clamp(0, 16) as u32) * 4
                        }
                    }
                    Length::GraphicsPushConstants => {
                        u64::from((all[3] as u32).min(GRAPHICS_PUSH_BYTES))
                    }
                    Length::ComputePushConstants => {
                        let size = all[3] as u32;
                        if size as usize > program::compute_bank::PUSH_BYTES {
                            return Err(call.fail(unsupported(
                                "nvnCommandBufferPushComputeConstants",
                                format!("{size} bytes of push data"),
                            )));
                        }
                        u64::from(size)
                    }
                    Length::Texture => {
                        texture_record(call, driver, address, data)?;
                        continue;
                    }
                    Length::Commands(kind) => {
                        let count = all[1];
                        if count > MAX_ITEMS {
                            return Err(too_many_items());
                        }
                        let count = count as usize;
                        if calls.capacity() - calls.len() < count {
                            commands::reserve_calls(calls, count)?;
                        }
                        let admitted = driver.recording_objects.recordings.admit();
                        for index in 0..count {
                            let handle =
                                guest::read_u64(call, element_address(address, index as u64)?)?;
                            commands::add_callees(&admitted, handle, kind, calls)?;
                        }
                        continue;
                    }
                    Length::Program => {
                        if address == 0 {
                            reserve(data, program::UNBOUND.len())?;
                            data.extend_from_slice(&program::UNBOUND);
                        } else {
                            let id = objects::load_id(call, address, "program")?;
                            let content =
                                driver.recording_objects.programs.read(id, |program| {
                                    let program = objects::found(program, "program")?;
                                    reserve(data, program.record().len())?;
                                    data.extend_from_slice(program.record());
                                    Ok(program.first_bound_content())
                                })?;
                            if let Some(content) = content {
                                driver.created_programs().bind(content);
                            }
                        }
                        continue;
                    }
                };
                copy(call, address, length as usize, data)?;
            }
            Ok(())
        },
    )?;
    commands::call_back(call, all[0], out);
    Ok(())
}

#[cold]
fn too_many_items() -> HostCallFailed {
    log::error!(target: "Nvn", "command item count exceeds the recording limit");
    HostCallFailed
}

/// Appends `length` bytes at `address` to `data`; zeros for a null pointer.
pub(crate) fn copy(call: &HostCall<'_>, address: u64, length: usize, data: &mut Vec<u8>) -> Result {
    reserve(data, length)?;
    let start = data.len();
    data.resize(start + length, 0);
    if address != 0 {
        guest::read(call, address, &mut data[start..])?;
    }
    Ok(())
}
/// Makes room in a recording's copied data for `length` more bytes.
#[inline]
pub(crate) fn reserve(data: &mut Vec<u8>, length: usize) -> Result {
    if data.capacity() - data.len() < length {
        grow_data(data, length)?;
    }
    Ok(())
}
#[cold]
#[inline(never)]
fn grow_data(data: &mut Vec<u8>, length: usize) -> Result {
    data.try_reserve(length).map_err(|_| {
        log::error!(target: "Nvn", "recording data exceeds host storage capacity");
        HostCallFailed
    })
}
fn resolve(call: &HostCall<'_>, address: u64, object: Object) -> Result<u64> {
    if address == 0 {
        return Ok(NONE);
    }
    let kind = match object {
        Object::TexturePool => "texture pool",
        Object::SamplerPool => "sampler pool",
    };
    Ok(objects::load_id(call, address, kind)?.into())
}
/// Appends the record of the texture at `address`, or of none for a null pointer.
pub(crate) fn texture_record(
    call: &HostCall<'_>,
    driver: &Driver,
    address: u64,
    data: &mut Vec<u8>,
) -> Result {
    reserve(data, texture::RECORD_SIZE)?;
    if address == 0 {
        texture::write_record(None, data);
        return Ok(());
    }
    texture::with_object(call, driver, address, |_, texture| {
        texture::write_record(Some(texture), data);
        Ok(())
    })
}

/// The address of element `index` of a guest array of 8-byte values; an array that wraps the
/// address space faults.
pub(crate) fn element_address(array: u64, index: u64) -> Result<u64> {
    index
        .checked_mul(8)
        .and_then(|offset| array.checked_add(offset))
        .ok_or_else(|| {
            log::error!(target: "Nvn", "array at {array:#x} wraps at element {index}");
            HostCallFailed
        })
}
