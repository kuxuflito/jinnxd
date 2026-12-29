//! Decode one channel's command words and route them to its engines.
use crate::{GpuArchitecture, channel::ChannelError};
use jinnxd_memory::copy::SharedBytes;
use std::ops::Range;

/// Command words read in place from guest memory, which guest threads may
/// write meanwhile, or from a copy taken at submission or of a non-contiguous
/// range. Each word is read when it is processed. After a FIFO syncpoint
/// wait that parks the channel, the rest of the buffer is copied when it
/// parks and runs from the copy; after a semaphore acquire, the rest is read
/// again when the acquire succeeds.
#[derive(Clone, Copy)]
pub struct CommandWords<'a>(SharedBytes<'a>);
impl<'a> CommandWords<'a> {
    /// The words of `bytes`, whose length is a multiple of four.
    pub(crate) fn in_place(bytes: SharedBytes<'a>) -> Self {
        debug_assert!(bytes.len().is_multiple_of(4));
        Self(bytes)
    }
    pub(crate) fn len(&self) -> usize {
        self.0.len() / 4
    }
    #[inline]
    pub(crate) fn get(&self, index: usize) -> Option<u32> {
        (index < self.len()).then(|| self.0.read_u32(index * 4))
    }
    /// The words at `range`. Panics unless `range` lies inside the words.
    pub(crate) fn range(self, range: Range<usize>) -> Self {
        Self(self.0.slice(range.start * 4..range.end * 4))
    }
    /// Copies the words' little-endian bytes to `output`, which is four bytes
    /// per word long. Panics otherwise.
    pub(crate) fn read_into(self, output: &mut [u8]) {
        self.0.read_into(output);
    }
}
impl<'a> From<&'a [u32]> for CommandWords<'a> {
    fn from(words: &'a [u32]) -> Self {
        // Guest command words are little-endian, as the x86-64 host.
        Self(SharedBytes::from(bytemuck::cast_slice::<u32, u8>(words)))
    }
}

/// Register or macro consumer selected by the packet subchannel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Engine {
    Fifo,
    Threed,
    Compute,
    InlineToMemory,
    Twod,
    Dma,
}

impl Engine {
    /// Every engine, at the position of its discriminant.
    pub(crate) const ALL: [Engine; 6] = [
        Self::Fifo,
        Self::Threed,
        Self::Compute,
        Self::InlineToMemory,
        Self::Twod,
        Self::Dma,
    ];
}
const _: () = {
    let mut index = 0;
    while index < Engine::ALL.len() {
        assert!(Engine::ALL[index] as usize == index);
        index += 1;
    }
};

/// Decoding state retained when a packet spans command buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PacketState {
    method: u32,
    subchannel: u8,
    remaining: u32,
    non_incrementing: bool,
    increment_once: bool,
}
impl PacketState {
    /// Moves past one data word of the packet.
    #[inline(always)]
    fn advance(&mut self) {
        if !self.non_incrementing {
            self.method += 1;
        }
        if self.increment_once {
            self.non_incrementing = true;
        }
        self.remaining -= 1;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MacroOperation {
    Start,
    Argument,
}

/// A macro start or argument word, with its command address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MacroCall {
    pub engine: Engine,
    pub index: u8,
    pub operation: MacroOperation,
    /// GPU address retained with the macro argument for indirect draws.
    pub gpu_va: u64,
    pub value: u32,
    pub last_call: bool,
    /// The word at `gpu_va` was not read: `value` is zero and the macro
    /// takes the word as a symbolic value.
    pub unread: bool,
}

/// A FIFO syncpoint wait: the channel waits until syncpoint `id` reaches
/// `threshold`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SyncpointWait {
    pub id: u32,
    pub threshold: u32,
}

/// What a parked channel waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Wait {
    /// A FIFO syncpoint wait.
    Syncpoint(SyncpointWait),
    /// A Host semaphore acquire.
    Semaphore(crate::semaphore::SemaphoreAcquire),
    /// The back applying every record before a ring position: the front
    /// parks a buffer whose fetch must see a Host write the back has not
    /// applied, before the words it fetches run.
    FetchSync(u64),
}

/// Whether the stream goes on after a FIFO method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Flow {
    Continue,
    /// The method is a wait that cannot end yet: the channel is parked
    /// after it.
    Park(Wait),
}

/// Where a parked buffer stopped: the index of the word after the wait, and
/// the wait.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Parked {
    pub resume: usize,
    pub wait: Wait,
}

/// Engine operations called synchronously by the command decoder.
pub(crate) trait ChannelClasses {
    /// Writes FIFO registers below method 0x60 and engine registers below 0xe00.
    fn write(&mut self, engine: Engine, byte_offset: u32, value: u32) -> Result<(), ChannelError>;
    /// Starts a macro or queues an argument for 3D or 2D; the last
    /// packet word executes it and flushes deferred draws.
    fn call_macro(&mut self, call: MacroCall) -> Result<(), ChannelError>;
    /// Loads consecutive inline words for the 3D, compute or inline engine.
    fn load_inline_data(
        &mut self,
        engine: Engine,
        words: CommandWords<'_>,
    ) -> Result<(), ChannelError>;
    /// Loads consecutive uniform update words into the 3D engine.
    fn constant_buffer_update(&mut self, words: CommandWords<'_>) -> Result<(), ChannelError>;
    /// Flushes pending uniform uploads at the end of a command buffer.
    fn flush_ubo_dirty(&mut self) -> Result<(), ChannelError>;
}

/// The classes a command stream feeds: the engine classes and the FIFO
/// methods, which can park the channel.
pub(crate) trait StreamClasses: ChannelClasses {
    /// Writes a FIFO method below 0x60.
    fn write_fifo(&mut self, byte_offset: u32, value: u32) -> Result<Flow, ChannelError>;
}

/// Packet state and subchannel bindings kept across one channel's buffers.
#[derive(Debug)]
pub(crate) struct CommandStream {
    state: PacketState,
    bindings: [Option<Engine>; 8],
    architecture: GpuArchitecture,
}
impl CommandStream {
    pub(crate) fn architecture(&self) -> GpuArchitecture {
        self.architecture
    }
    pub(crate) fn new(architecture: GpuArchitecture) -> Self {
        Self {
            state: PacketState::default(),
            architecture,
            bindings: if architecture == GpuArchitecture::Ampere {
                [None; 8]
            } else {
                [
                    Some(Engine::Threed),
                    Some(Engine::Compute),
                    Some(Engine::InlineToMemory),
                    Some(Engine::Twod),
                    Some(Engine::Dma),
                    None,
                    None,
                    None,
                ]
            },
        }
    }
}

const LOAD_INLINE_DATA: u32 = 0x6d;
const UNIFORM_BUFFER_UPDATE_DATA: u32 = 0x8e4;

impl CommandStream {
    /// Processes the buffer at GPU address `base` from word `start`, then
    /// flushes uniform uploads. A FIFO wait that cannot end yet stops
    /// processing after the wait word, without the flush, and returns where
    /// to resume.
    #[inline]
    pub(crate) fn process(
        &mut self,
        base: u64,
        words: CommandWords<'_>,
        start: usize,
        classes: &mut impl StreamClasses,
    ) -> Result<Option<Parked>, ChannelError> {
        let state = &mut self.state;
        let bindings = &mut self.bindings;
        let fifo_methods = match self.architecture {
            GpuArchitecture::Maxwell => FIFO_METHODS,
            GpuArchitecture::Ampere => 0x100 / 4,
        };
        let mut index = start;
        while let Some(command) = words.get(index) {
            if state.remaining != 0 {
                // Batch consecutive inline data words.
                if state.method == LOAD_INLINE_DATA
                    && state.non_incrementing
                    && let Some(
                        engine @ (Engine::Threed | Engine::Compute | Engine::InlineToMemory),
                    ) = bindings[state.subchannel as usize]
                {
                    let count = (state.remaining as usize).min(words.len() - index);
                    classes.load_inline_data(engine, words.range(index..index + count))?;
                    index += count;
                    state.remaining -= count as u32;
                    continue;
                }
                if state.method < fifo_methods {
                    let flow = write_fifo(
                        classes,
                        self.architecture,
                        &mut bindings[state.subchannel as usize],
                        state.method,
                        command,
                    )?;
                    state.advance();
                    index += 1;
                    if let Flow::Park(wait) = flow {
                        return Ok(Some(Parked {
                            resume: index,
                            wait,
                        }));
                    }
                    continue;
                }
                let gpu_va = base.wrapping_add(index as u64 * 4);
                let last_call = state.remaining == 1;
                send(
                    classes,
                    self.architecture,
                    gpu_va,
                    state.method,
                    command,
                    bound_engine(self.architecture, bindings, state.subchannel)?,
                    last_call,
                )?;
                state.advance();
                index += 1;
            } else {
                let method = command & 0xfff;
                let subchannel = ((command >> 13) & 7) as u8;
                let count = (command >> 16) & 0x1fff;
                let opcode = command >> 29;
                // Consume a complete non-incrementing uniform update packet.
                if method == UNIFORM_BUFFER_UPDATE_DATA
                    && opcode == 3
                    && bindings[subchannel as usize] == Some(Engine::Threed)
                    && (count as usize) < words.len() - index
                {
                    let data = words.range(index + 1..index + 1 + count as usize);
                    classes.constant_buffer_update(data)?;
                    index += 1 + count as usize;
                    continue;
                }
                match opcode {
                    // Incrementing, non-incrementing and increment-once packets.
                    1 | 3 | 5 => {
                        *state = PacketState {
                            method,
                            subchannel,
                            remaining: count,
                            non_incrementing: opcode == 3,
                            increment_once: opcode == 5,
                        };
                    }
                    // Immediate-data packet.
                    4 if method < fifo_methods => {
                        if let Flow::Park(wait) = write_fifo(
                            classes,
                            self.architecture,
                            &mut bindings[subchannel as usize],
                            method,
                            count,
                        )? {
                            return Ok(Some(Parked {
                                resume: index + 1,
                                wait,
                            }));
                        }
                    }
                    4 => {
                        let gpu_va = base.wrapping_add(index as u64 * 4);
                        send(
                            classes,
                            self.architecture,
                            gpu_va,
                            method,
                            count,
                            bound_engine(self.architecture, bindings, subchannel)?,
                            true,
                        )?;
                    }
                    _ => {}
                }
                index += 1;
            }
        }
        classes.flush_ubo_dirty()?;
        Ok(None)
    }
    /// Whether the next `count` words are all data of the current packet
    /// and each calls a macro of the compute class, the class that keeps
    /// symbolic values: a non-incrementing or increment-once macro packet
    /// covers them.
    pub(crate) fn feeds_macro(&self, count: u32) -> bool {
        let state = &self.state;
        let last_method = if state.non_incrementing {
            state.method
        } else {
            state.method + u32::from(state.increment_once && count > 1)
        };
        self.architecture == GpuArchitecture::Ampere
            && count != 0
            && state.remaining >= count
            && state.method >= 0xe00
            && last_method <= 0xfff
            && (state.non_incrementing || state.increment_once)
            && self.bindings[state.subchannel as usize] == Some(Engine::Compute)
    }
    /// Sends the next `count` words, which `feeds_macro` admitted, to their
    /// macro as unread words at GPU addresses from `base`, advancing the
    /// packet as the words would, then flushes uniform uploads.
    pub(crate) fn process_unread(
        &mut self,
        base: u64,
        count: u32,
        classes: &mut impl StreamClasses,
    ) -> Result<(), ChannelError> {
        let engine = bound_engine(self.architecture, &self.bindings, self.state.subchannel)?
            .expect("feeds_macro admitted a bound macro class");
        for index in 0..count {
            let state = &mut self.state;
            classes.call_macro(MacroCall {
                engine,
                index: ((state.method >> 1) & 0x7f) as u8,
                operation: if state.method & 1 != 0 {
                    MacroOperation::Argument
                } else {
                    MacroOperation::Start
                },
                gpu_va: base.wrapping_add(u64::from(index) * 4),
                value: 0,
                last_call: state.remaining == 1,
                unread: true,
            })?;
            state.advance();
        }
        classes.flush_ubo_dirty()
    }
}

/// The engine classes' WAIT_FOR_IDLE method.
const WAIT_FOR_IDLE: u32 = 0x110 / 4;

/// Maxwell routes FIFO and shared macro-upload methods below this boundary
/// through `StreamClasses::write_fifo`.
const FIFO_METHODS: u32 = 0x60;

#[inline]
fn bound_engine(
    architecture: GpuArchitecture,
    bindings: &[Option<Engine>; 8],
    subchannel: u8,
) -> Result<Option<Engine>, ChannelError> {
    let engine = bindings[subchannel as usize];
    if architecture == GpuArchitecture::Ampere && engine.is_none() {
        return Err(ChannelError::UnboundSubchannel(subchannel));
    }
    Ok(engine)
}

/// Resolves SET_OBJECT before the FIFO owner loses the packet subchannel.
#[inline]
fn write_fifo(
    classes: &mut impl StreamClasses,
    architecture: GpuArchitecture,
    binding: &mut Option<Engine>,
    method: u32,
    value: u32,
) -> Result<Flow, ChannelError> {
    const SET_OBJECT: u32 = 0;
    if method == SET_OBJECT {
        *binding = Some(object_engine(architecture, value)?);
        return Ok(Flow::Continue);
    }
    classes.write_fifo(method * 4, value)
}

#[cold]
#[inline(never)]
fn object_engine(architecture: GpuArchitecture, value: u32) -> Result<Engine, ChannelError> {
    const AMPERE_B: u32 = 0xc797;
    const AMPERE_COMPUTE_B: u32 = 0xc7c0;
    const AMPERE_DMA_COPY_B: u32 = 0xc7b5;
    const MAXWELL_B: u32 = 0xb197;
    const MAXWELL_COMPUTE_B: u32 = 0xb1c0;
    const KEPLER_INLINE_TO_MEMORY_B: u32 = 0xa140;
    const FERMI_TWOD_A: u32 = 0x902d;
    const MAXWELL_DMA_COPY_A: u32 = 0xb0b5;
    match (architecture, value) {
        (GpuArchitecture::Ampere, AMPERE_B) => Ok(Engine::Threed),
        (GpuArchitecture::Ampere, AMPERE_COMPUTE_B) => Ok(Engine::Compute),
        (GpuArchitecture::Ampere, AMPERE_DMA_COPY_B) => Ok(Engine::Dma),
        (GpuArchitecture::Ampere, KEPLER_INLINE_TO_MEMORY_B) => Ok(Engine::InlineToMemory),
        (GpuArchitecture::Ampere, FERMI_TWOD_A) => Ok(Engine::Twod),
        (GpuArchitecture::Maxwell, MAXWELL_B) => Ok(Engine::Threed),
        (GpuArchitecture::Maxwell, MAXWELL_COMPUTE_B) => Ok(Engine::Compute),
        (GpuArchitecture::Maxwell, KEPLER_INLINE_TO_MEMORY_B) => Ok(Engine::InlineToMemory),
        (GpuArchitecture::Maxwell, FERMI_TWOD_A) => Ok(Engine::Twod),
        (GpuArchitecture::Maxwell, MAXWELL_DMA_COPY_A) => Ok(Engine::Dma),
        _ => Err(ChannelError::UnsupportedObject(value)),
    }
}

/// Routes an engine method to a register or macro.
#[inline(always)]
fn send(
    classes: &mut impl ChannelClasses,
    architecture: GpuArchitecture,
    gpu_va: u64,
    method: u32,
    value: u32,
    engine: Option<Engine>,
    last_call: bool,
) -> Result<(), ChannelError> {
    let Some(engine) = engine else {
        return Ok(());
    };
    // The 3D and compute classes' WAIT_FOR_IDLE goes to the FIFO class,
    // which runs it for every class below 0x180 on Switch 1.
    if architecture == GpuArchitecture::Ampere
        && method == WAIT_FOR_IDLE
        && matches!(engine, Engine::Threed | Engine::Compute)
    {
        return classes.write(Engine::Fifo, method * 4, value);
    }
    // Methods from 0xe00 call macros on the classes that have them. Other
    // Ampere classes take the method themselves, and Maxwell drops it.
    if method >= 0xe00 && !calls_macros(architecture, engine) {
        return match architecture {
            GpuArchitecture::Maxwell => Ok(()),
            GpuArchitecture::Ampere => classes.write(engine, method * 4, value),
        };
    }
    if method < 0xe00 {
        return classes.write(engine, method * 4, value);
    }
    classes.call_macro(MacroCall {
        engine,
        index: ((method >> 1) & 0x7f) as u8,
        operation: if method & 1 != 0 {
            MacroOperation::Argument
        } else {
            MacroOperation::Start
        },
        gpu_va,
        value,
        last_call,
        unread: false,
    })
}

/// Whether `engine`'s methods from 0xe00 call macros. Every Ampere class
/// has CALL_MME methods, and they share one macro RAM; jinnxd runs them for
/// the 3D and compute classes.
fn calls_macros(architecture: GpuArchitecture, engine: Engine) -> bool {
    match architecture {
        GpuArchitecture::Maxwell => matches!(engine, Engine::Threed | Engine::Twod),
        GpuArchitecture::Ampere => matches!(engine, Engine::Threed | Engine::Compute),
    }
}

#[cfg(test)]
#[path = "../tests/unit/command_state.rs"]
mod command_state_tests;

#[cfg(test)]
#[path = "../tests/unit/command_reference.rs"]
mod command_reference_tests;
