//! The GPU front: the queue and channel scheduling, command fetch and
//! decoding, the FIFO class and macros. Macros run against each channel's
//! register mirror; the engine work goes to the back as records.
use super::host_writes::HostWrites;
use super::mirror::{MACRO_REGISTER_BYTES, RegisterMirror};
use super::record::Record;
use super::ring::{Link, MAX_DATA_WORDS};
use super::{MethodContext, method_error};
use crate::channel::{
    ChannelProcessor, CommandBuffer, FifoClasses, FifoSemaphore, Next, ParkedBuffer, QueueOwner,
};
use crate::compute::LOAD_INLINE_DATA;
use crate::macro_engine::HleDevice;
use crate::semaphore::SemaphoreAcquire;
use crate::{
    ChannelClasses, ChannelContext, ChannelError, ChannelId, CommandWords, Engine, GpuAddressSpace,
    GpuArchitecture, GpuRuntime, GuestDraw, KnownMacro, MacroArgument, MacroCall, MacroDevice,
    MacroEngine, MacroError, MacroOperation, MacroSymbol, RegisterError, ThreedError,
    threed_registers,
};
use jinnxd_memory::MemoryRange;
use std::collections::{BTreeMap, VecDeque};

/// The FIFO's shadow RAM control, which the mirror also follows.
const SHADOW_CONTROL: u32 = 0x124;
/// The FIFO's wait-for-idle, which completes every engine write before it.
const WAIT_FOR_IDLE: u32 = 0x110;
/// The Host's reference count method (SET_REF), which waits until the
/// engine is idle; jinnxd applies it as the command buffer barrier.
const COMMAND_BUFFER_BARRIER: u32 = 0x50;

/// Whether reading the words of `buffer` would wait: a write the back has
/// not applied may reach them, or their tracked read would run the action
/// of a resource that holds newer data, such as a GPU write.
fn read_waits(
    buffer: &CommandBuffer,
    space: &GpuAddressSpace,
    context: &ChannelContext,
    host_writes: &mut HostWrites,
    link: &mut Link,
) -> Result<bool, ChannelError> {
    let (address, size) = buffer
        .fetched_range()
        .expect("a buffer that feeds a macro is read from memory");
    if host_writes.may_reach(space, address, size, || link.consumed()) {
        return Ok(true);
    }
    Ok(space.read_signals_tracking(&context.memory.device_view(), address, size as usize)?)
}

/// The macro policy of every channel's macro engine.
#[derive(Clone, Copy)]
pub(super) struct MacroSettings {
    pub(super) jit: bool,
    pub(super) hle: bool,
    /// The renderer draws with indirect counts, which one recognized macro
    /// needs.
    pub(super) indirect_count: bool,
    /// The renderer dispatches every group count a QMD holds from GPU
    /// memory, which macros need to take their arguments unread.
    pub(super) gpu_group_counts: bool,
}

pub(super) struct Front {
    queue: QueueOwner,
    runtime: GpuRuntime,
    /// The words of the buffer being processed, when they are read at
    /// dispatch; the allocation is kept for the next buffer.
    command_words: Vec<u32>,
    /// On the heap so that map insertion and removal move pointers rather
    /// than the macro engine and the mirror.
    channels: BTreeMap<ChannelId, Box<FrontChannel>>,
    current_channel: Option<ChannelId>,
    macros: MacroSettings,
    architecture: GpuArchitecture,
    host_writes: HostWrites,
    /// The words of a macro's pending inline data run, at most
    /// `MAX_DATA_WORDS`; the allocation is made once and kept.
    inline_words: Vec<u32>,
}

/// A channel's command state on the front.
struct FrontChannel {
    /// Packet state and FIFO registers.
    processor: ChannelProcessor,
    context: ChannelContext,
    memory_manager: crate::ChannelMemoryManager,
    macros: MacroEngine,
    mirror: RegisterMirror,
}

impl Front {
    pub(super) fn new(
        queue: QueueOwner,
        macros: MacroSettings,
        architecture: GpuArchitecture,
    ) -> Self {
        Self {
            runtime: queue.runtime(),
            queue,
            command_words: Vec::new(),
            channels: BTreeMap::new(),
            current_channel: None,
            macros,
            architecture,
            host_writes: HostWrites::default(),
            inline_words: Vec::with_capacity(MAX_DATA_WORDS),
        }
    }
    pub(super) fn runtime(&self) -> &GpuRuntime {
        &self.runtime
    }
    /// Runs queued buffers until empty, interrupted or failed, then closes
    /// destroyed channels and publishes every record to the back.
    pub(super) fn dispatch(&mut self, link: &mut Link) -> Result<(), ChannelError> {
        link.begin_pass()?;
        let result = self.run_queue(link);
        let mut closed = Ok(());
        self.channels.retain(|&id, channel| {
            let destroyed = channel.context.is_destroyed();
            if destroyed && closed.is_ok() {
                closed = link.push(Record::CloseChannel(id));
            }
            !destroyed
        });
        if self
            .current_channel
            .is_some_and(|id| !self.channels.contains_key(&id))
        {
            self.current_channel = None;
        }
        result.and(closed).and(link.publish())
    }
    /// Ends the counter consumers and drops every channel.
    pub(super) fn retire(&mut self) {
        self.queue.join_counters();
        self.channels.clear();
        self.current_channel = None;
    }
    fn run_queue(&mut self, link: &mut Link) -> Result<(), ChannelError> {
        self.queue.begin_dispatch()?;
        while let Some(next) = self.queue.next_buffer(|| link.consumed())? {
            match next {
                Next::Buffer(id, buffer) => {
                    if let Some(parked) = self.process(id, buffer, link)? {
                        self.queue.park(id, parked)?;
                    }
                }
                Next::WaitForBack(position) => link.wait_for_back(position)?,
            }
        }
        Ok(())
    }
    /// Processes one buffer, or the rest of a parked one, which it returns
    /// when a wait parks it again. A buffer whose fetch must see a Host
    /// write the back has not applied is returned unread, parked until the
    /// back applies the fetch sync pushed for it: the front runs the other
    /// channels meanwhile, as the console's other channels run while one
    /// waits for its engines.
    fn process(
        &mut self,
        id: ChannelId,
        buffer: CommandBuffer,
        link: &mut Link,
    ) -> Result<Option<ParkedBuffer>, ChannelError> {
        if self.current_channel != Some(id) && !self.enter_channel(id, link)? {
            return Ok(None);
        }
        let FrontChannel {
            processor,
            context,
            memory_manager,
            macros,
            mirror,
        } = &mut **self.channels.get_mut(&id).unwrap();
        // A resumed buffer reads no words and accounts for no flush skip; a
        // buffer that waited for a fetch sync keeps the decision made before.
        let flush = match buffer.synced_flush() {
            Some(flush) => flush,
            None => buffer.is_resumed() || macros.flushes_next_buffer(),
        };
        let space = memory_manager.current();
        // The words a macro takes unread need no read, and so no wait; words a
        // read would not wait for are read.
        if self.macros.hle
            && self.macros.gpu_group_counts
            && flush
            && processor.feeds_macro(&buffer)
            && read_waits(&buffer, space, context, &mut self.host_writes, link)?
        {
            link.push(Record::BufferBegin)?;
            processor.process_unread(
                context,
                &buffer,
                FrontClasses {
                    macros,
                    mirror,
                    link,
                    space,
                    context,
                    host_writes: &mut self.host_writes,
                    inline_words: &mut self.inline_words,
                    acquire_synced: false,
                },
            )?;
            link.publish()?;
            return Ok(None);
        }
        // A buffer that waited for its fetch sync sees every write before
        // it; later writes are the work of other channels, which the front
        // ran after this fetch.
        if buffer.synced_flush().is_none()
            && let Some((address, size)) = buffer.fetched_range()
            && self
                .host_writes
                .may_reach(space, address, size, || link.consumed())
        {
            link.push(Record::FetchSync)?;
            self.host_writes.fetch_sync(link.written());
            link.publish()?;
            return Ok(Some(buffer.park_for_fetch(link.written(), flush)));
        }
        link.push(Record::BufferBegin)?;
        let parked = processor.process(
            context,
            space,
            &buffer,
            flush,
            &mut self.command_words,
            FrontClasses {
                macros,
                mirror,
                link,
                space,
                context,
                host_writes: &mut self.host_writes,
                inline_words: &mut self.inline_words,
                acquire_synced: false,
            },
        )?;
        if parked.is_some() {
            link.push(Record::BufferPark)?;
        }
        // A blocked queue waits for syncpoint increments these records may
        // make.
        link.publish()?;
        Ok(parked)
    }
    /// Gives the engines to channel `id`, opening it on first use; false
    /// when the channel closed before its first buffer ran.
    #[cold]
    #[inline(never)]
    fn enter_channel(&mut self, id: ChannelId, link: &mut Link) -> Result<bool, ChannelError> {
        if !self.channels.contains_key(&id) {
            let Ok(context) = self.runtime.channel_context(id) else {
                return Ok(false);
            };
            link.open_channel(id, context.clone())?;
            let mut macros = MacroEngine::new(self.architecture);
            macros.set_jit_enabled(self.macros.jit);
            macros.set_hle_enabled(self.macros.hle, self.macros.indirect_count);
            let channel = FrontChannel {
                processor: ChannelProcessor::new(self.architecture),
                memory_manager: crate::ChannelMemoryManager::new(context.live_binding()),
                context,
                macros,
                mirror: RegisterMirror::new(self.architecture),
            };
            self.channels.insert(id, Box::new(channel));
        }
        link.push(Record::EnterChannel(id))?;
        self.current_channel = Some(id);
        Ok(true)
    }
}

/// The channel whose buffer the front processes: its macro engine and
/// register mirror, and the back that applies its records.
struct FrontClasses<'a> {
    macros: &'a mut MacroEngine,
    mirror: &'a mut RegisterMirror,
    link: &'a mut Link,
    /// The channel's address space, which places FIFO semaphore writes
    /// and macro DMA.
    space: &'a GpuAddressSpace,
    /// The channel, whose memory and syncpoints Host acquires read and
    /// whose memory macro DMA reads and writes.
    context: &'a ChannelContext,
    host_writes: &'a mut HostWrites,
    inline_words: &'a mut Vec<u32>,
    /// The back published its work after the acquire being run read its
    /// value unmet.
    acquire_synced: bool,
}

impl FrontClasses<'_> {
    /// Takes FIFO methods at and above 0x100 and the command buffer barrier:
    /// macro uploads stay on the front, and the shadow RAM control also goes
    /// to the mirror.
    #[cold]
    #[inline(never)]
    fn write_fifo(&mut self, offset: u32, value: u32) -> Result<(), ChannelError> {
        let failure = || MethodContext::write(Engine::Fifo, offset);
        if self
            .macros
            .write_upload(offset, value)
            .map_err(|error| method_error(failure, error.into()))?
        {
            return Ok(());
        }
        if offset == SHADOW_CONTROL {
            self.mirror.set_shadow_control(value);
        }
        self.link.push_write(Engine::Fifo, offset, value)?;
        if offset == WAIT_FOR_IDLE || offset == COMMAND_BUFFER_BARRIER {
            self.host_writes.wait_for_idle(self.link.written());
        }
        Ok(())
    }
    /// Applies a 3D method write to the mirror; false when the back need
    /// not receive it. In debug builds it checks the mirror first when the
    /// write runs an operation on the engine's state.
    #[inline(always)]
    fn write_threed(&mut self, offset: u32, value: u32) -> Result<bool, ChannelError> {
        check_mirror_before_operation(offset, self.mirror, self.link)?;
        self.mirror.write_threed(offset, value).map_err(|error| {
            method_error(
                || MethodContext::write(Engine::Threed, offset),
                error.into(),
            )
        })
    }
    /// Applies a 2D method write to a register the mirror knows.
    #[inline(never)]
    fn write_twod(&mut self, offset: u32, value: u32) -> Result<(), ChannelError> {
        self.mirror.write_twod(offset, value).map_err(|error| {
            method_error(|| MethodContext::write(Engine::Twod, offset), error.into())
        })
    }
    /// Takes a macro method of the 3D or compute class; true when the
    /// macro engine keeps it.
    #[cold]
    #[inline(never)]
    fn write_class_macro_method(
        &mut self,
        engine: Engine,
        offset: u32,
        value: u32,
    ) -> Result<bool, ChannelError> {
        let mut device = FrontMacro {
            target: engine,
            mirror: self.mirror,
            link: self.link,
            space: self.space,
            context: self.context,
            host_writes: self.host_writes,
            inline_words: self.inline_words,
        };
        let written = self.macros.write_class_method(offset, value, &mut device);
        device
            .finish(written)
            .map_err(|error| error.into_channel(|| MethodContext::write(engine, offset)))
    }
    /// Runs a complete macro invocation, then lets the back issue the draws
    /// it deferred.
    #[inline(never)]
    fn execute_macro(&mut self, call: MacroCall) -> Result<(), ChannelError> {
        check_mirror(self.mirror, self.link)?;
        let mut device = FrontMacro {
            target: call.engine,
            mirror: self.mirror,
            link: self.link,
            space: self.space,
            context: self.context,
            host_writes: self.host_writes,
            inline_words: self.inline_words,
        };
        let executed = self.macros.execute(call.index, &mut device);
        device
            .finish(executed)
            .map_err(|error| error.into_channel(|| MethodContext::call_macro(&call)))?;
        self.link.push(Record::MacroEnd {
            target: call.engine,
            index: call.index,
        })
    }
}

impl ChannelClasses for FrontClasses<'_> {
    /// Inlined into the decoder: a 3D write goes through the mirror, which
    /// drops the ones that change nothing, and costs a ring word otherwise.
    #[inline(always)]
    fn write(&mut self, engine: Engine, offset: u32, value: u32) -> Result<(), ChannelError> {
        // On Ampere the 3D and compute classes carry the upload and memory
        // methods of the macro engine they share.
        if matches!(engine, Engine::Threed | Engine::Compute)
            && crate::macro_engine::is_class_method(offset)
            && self.write_class_macro_method(engine, offset, value)?
        {
            return Ok(());
        }
        match engine {
            Engine::Fifo => return self.write_fifo(offset, value),
            Engine::Threed => {
                if !self.write_threed(offset, value)? {
                    return Ok(());
                }
            }
            Engine::Twod if self.mirror.knows_twod(offset) => self.write_twod(offset, value)?,
            _ => {}
        }
        self.link.push_write(engine, offset, value)
    }
    fn call_macro(&mut self, call: MacroCall) -> Result<(), ChannelError> {
        let queued = match (call.operation, call.unread) {
            (MacroOperation::Start, false) => self.macros.start(call.index, call.value),
            (MacroOperation::Argument, false) => {
                self.macros.argument(call.index, call.gpu_va, call.value)
            }
            (MacroOperation::Start, true) => self.macros.start_unread(call.index, call.gpu_va),
            (MacroOperation::Argument, true) => {
                self.macros.argument_unread(call.index, call.gpu_va)
            }
        };
        queued.map_err(|error| method_error(|| MethodContext::call_macro(&call), error.into()))?;
        if !call.last_call {
            return Ok(());
        }
        self.execute_macro(call)
    }
    fn load_inline_data(
        &mut self,
        engine: Engine,
        words: CommandWords<'_>,
    ) -> Result<(), ChannelError> {
        if engine == Engine::Threed
            && self.mirror.architecture() == GpuArchitecture::Ampere
            && words.len() != 0
        {
            // The mirror and the back must receive the same final value,
            // even when the guest changes the command words during copying.
            if words.len() > 1 {
                self.link.push(Record::InlineData {
                    engine,
                    words: words.range(0..words.len() - 1),
                })?;
            }
            let value = words
                .get(words.len() - 1)
                .expect("the inline packet has a data word");
            return self.write(engine, LOAD_INLINE_DATA, value);
        }
        self.link.push(Record::InlineData { engine, words })
    }
    fn constant_buffer_update(&mut self, words: CommandWords<'_>) -> Result<(), ChannelError> {
        self.mirror.uniform_data(words.len()).map_err(|error| {
            method_error(
                || MethodContext::data("uniform buffer data", Engine::Threed, words.len()),
                error.into(),
            )
        })?;
        self.link.push(Record::UniformData(words))
    }
    // Inlined: it runs at the end of every buffer.
    #[inline(always)]
    fn flush_ubo_dirty(&mut self) -> Result<(), ChannelError> {
        self.link.push(Record::BufferEnd)
    }
}

impl FifoClasses for FrontClasses<'_> {
    fn drain(&mut self) -> Result<(), ChannelError> {
        self.link.drain()
    }
    /// Ends the wait. An acquire that succeeded then has the back publish
    /// the work it applied with a strict host sync, unless the back already
    /// published its work when the acquire read the value unmet: the tracked
    /// reads of the fetches after the acquire wait for what an engine wrote
    /// before the release that met it, as a Switch 2 channel's fetches
    /// follow that work. The back wrote the value as it applied the release,
    /// after the work before it, so the sync need not wait for the records
    /// queued since. This covers a value met at its first read and one met
    /// while the channel was parked.
    fn wait_ended(&mut self, acquire: Option<SemaphoreAcquire>) -> Result<(), ChannelError> {
        debug_assert!(
            acquire.is_none() || self.mirror.architecture() == GpuArchitecture::Ampere,
            "Switch 1 acquires do not wait"
        );
        let address = acquire
            .and_then(|acquire| acquire.memory_range())
            .and_then(|(address, _)| self.space.translate(address).ok());
        self.link.push(Record::WaitEnded(address))?;
        if acquire.is_some() && !std::mem::take(&mut self.acquire_synced) {
            self.link.sync_applied()?;
        }
        Ok(())
    }
    fn syncpoint_increment(&mut self, id: u32) -> Result<(), ChannelError> {
        self.link.push(Record::SyncpointIncrement(id))
    }
    fn semaphore(&mut self, semaphore: FifoSemaphore) -> Result<(), ChannelError> {
        self.link.push(Record::Semaphore(semaphore))?;
        let position = self.link.written();
        if semaphore.waits_for_idle() {
            self.host_writes.wait_for_idle(position);
        } else {
            let link = &mut *self.link;
            self.host_writes
                .semaphore(self.space, semaphore.address(), position, || {
                    link.consumed()
                });
        }
        Ok(())
    }
    fn host_wait_for_idle(&mut self) {
        self.host_writes.wait_for_idle(self.link.written());
    }
    /// Lets the back apply the Host writes that may reach the value first,
    /// as the Host runs its methods in order. When the value does not meet
    /// the acquire, the back publishes its work with a host sync, so that
    /// the tracked read waits for what an engine wrote, and the read is
    /// repeated. The sync is an ordered one (`Record::AcquireSync`): the
    /// recording that holds that work is submitted when something waits
    /// for the sync, with the recording's next submission, or once the host
    /// GPU has nothing else of its queue to run. Releases check the acquire
    /// from before its first read (`ChannelContext::watch_acquire`), so a
    /// value the drains publish and replace still meets it.
    fn acquire_met(&mut self, acquire: SemaphoreAcquire) -> Result<bool, ChannelError> {
        let context = self.context;
        if let Some((address, size)) = acquire.memory_range() {
            context.watch_acquire(self.space, acquire)?;
            let link = &mut *self.link;
            if self
                .host_writes
                .may_reach(self.space, address, size, || link.consumed())
            {
                link.drain()?;
            }
        }
        if context.acquire_met(self.space, acquire)? {
            return Ok(true);
        }
        self.link.push(Record::AcquireSync)?;
        self.link.drain()?;
        self.acquire_synced = true;
        context.acquire_met(self.space, acquire)
    }
}

/// Why a macro failed on the front: the macro or the mirror, or a record
/// the back applied, whose error names its own method.
enum FrontError {
    Macro(ThreedError),
    Back(ChannelError),
}
impl FrontError {
    /// The channel error, naming the method `failure` gives when the front
    /// failed.
    fn into_channel(self, failure: impl Fn() -> MethodContext) -> ChannelError {
        match self {
            Self::Back(error) => error,
            Self::Macro(error) => method_error(failure, error),
        }
    }
}
impl From<MacroError> for FrontError {
    fn from(error: MacroError) -> Self {
        Self::Macro(error.into())
    }
}
impl From<ThreedError> for FrontError {
    fn from(error: ThreedError) -> Self {
        Self::Macro(error)
    }
}
impl From<RegisterError> for FrontError {
    fn from(error: RegisterError) -> Self {
        Self::Macro(error.into())
    }
}

/// The value a macro on `target` reads at `offset`. A register the mirror
/// does not follow yet is taken from the back first.
#[inline]
fn read_mirror(
    mirror: &mut RegisterMirror,
    link: &mut Link,
    target: Engine,
    offset: u32,
) -> Result<u32, FrontError> {
    if mirror.needs_back(target, offset) {
        take_from_back(mirror, link, target, offset)?;
    }
    Ok(mirror.macro_read(target, offset)?)
}

/// A compute register, which the mirror does not follow, read from the back
/// once it applied every record. Macros read zero at and above the macro
/// methods, as they do from the 3D class.
#[cold]
#[inline(never)]
fn read_compute(link: &mut Link, offset: u32) -> Result<u32, FrontError> {
    if offset >= MACRO_REGISTER_BYTES {
        return Ok(0);
    }
    link.read_compute_register(offset).map_err(FrontError::Back)
}

/// Copies a register from the back once it applied every record.
#[cold]
#[inline(never)]
fn take_from_back(
    mirror: &mut RegisterMirror,
    link: &mut Link,
    target: Engine,
    offset: u32,
) -> Result<(), FrontError> {
    let registers = link.share_registers().map_err(FrontError::Back)?;
    Ok(mirror.take(target, offset, &registers.threed, &registers.twod)?)
}

/// In debug builds, lets the back apply every record and panics when the
/// mirror differs from its registers.
fn check_mirror(mirror: &mut RegisterMirror, link: &mut Link) -> Result<(), ChannelError> {
    if !cfg!(debug_assertions) {
        return Ok(());
    }
    let registers = link.share_registers()?;
    if let Some(difference) = mirror.difference(&registers.threed, &registers.twod) {
        panic!("{difference}");
    }
    Ok(())
}

/// In debug builds, checks the mirror before each 3D operation callback,
/// every callback but the ones that append data
/// (`WriteCallback::appends_data`): a known register whose mirror value
/// differs from the back's, so that a write which would change it was
/// dropped, shows here before a later write can hide it.
#[inline(always)]
fn check_mirror_before_operation(
    offset: u32,
    mirror: &mut RegisterMirror,
    link: &mut Link,
) -> Result<(), ChannelError> {
    if cfg!(debug_assertions)
        && crate::threed_callbacks::register_callback(offset)
            .is_some_and(|callback| !callback.appends_data())
    {
        check_mirror(mirror, link)?;
    }
    Ok(())
}

/// A macro's registers and guest memory on the front: it reads the mirror,
/// and each write updates the mirror; a write reaches the back when it changes
/// state or runs an action. A recognized macro applies its register changes
/// through the mirror and reaches the back whole. A macro DMA write reaches
/// guest memory after the back has applied and published preceding work; a
/// read, after the back published the preceding work that may write guest
/// memory.
///
/// Consecutive `LOAD_INLINE_DATA` writes of a 3D or compute macro reach the
/// back as one run, which the inline engine writes to memory at once. The run
/// goes out before the macro's next other write, read, recognized macro or
/// DMA and when the macro ends, so every record keeps its order against the
/// words. A run longer than one data record goes out in full records as it
/// grows.
struct FrontMacro<'a> {
    target: Engine,
    mirror: &'a mut RegisterMirror,
    link: &'a mut Link,
    space: &'a GpuAddressSpace,
    /// The channel, whose memory macro DMA reads and writes and whose
    /// counter reports a DMA read waits for.
    context: &'a ChannelContext,
    host_writes: &'a mut HostWrites,
    /// The pending inline data run, empty between macro actions of other
    /// kinds and never longer than `MAX_DATA_WORDS`.
    inline_words: &'a mut Vec<u32>,
}
impl FrontMacro<'_> {
    /// Adds `words` to the pending inline data run. A full run goes to the
    /// back as one data record when another word follows it, so the run's
    /// last word stays pending for the register write that ends it.
    fn queue_inline_data(&mut self, mut words: &[u32]) -> Result<(), FrontError> {
        while !words.is_empty() {
            if self.inline_words.len() == MAX_DATA_WORDS {
                let pushed = self.link.push(Record::InlineData {
                    engine: self.target,
                    words: self.inline_words.as_slice().into(),
                });
                self.inline_words.clear();
                pushed.map_err(FrontError::Back)?;
            }
            let room = MAX_DATA_WORDS - self.inline_words.len();
            let (queued, rest) = words.split_at(room.min(words.len()));
            self.inline_words.extend_from_slice(queued);
            words = rest;
        }
        Ok(())
    }
    /// Whether the target's `LOAD_INLINE_DATA` loads the shared inline
    /// engine, so that its words can travel as one run.
    fn batches_inline_data(&self) -> bool {
        matches!(self.target, Engine::Threed | Engine::Compute)
    }
    /// Sends the pending inline data run, then ends the macro's work with
    /// `result`, the first error of the two.
    fn finish<T>(mut self, result: Result<T, FrontError>) -> Result<T, FrontError> {
        let flushed = self.flush_inline_data();
        result.and_then(|value| flushed.map(|()| value))
    }
    /// Sends the pending inline data run.
    fn flush_inline_data(&mut self) -> Result<(), FrontError> {
        if self.inline_words.is_empty() {
            return Ok(());
        }
        let words = std::mem::take(self.inline_words);
        let sent = self.send_inline_data(&words);
        *self.inline_words = words;
        self.inline_words.clear();
        sent
    }
    /// Sends inline words as one record and the last word as a register
    /// write, so that the mirror and the back keep the same final value.
    fn send_inline_data(&mut self, words: &[u32]) -> Result<(), FrontError> {
        let Some((&last, prefix)) = words.split_last() else {
            return Ok(());
        };
        if !prefix.is_empty() {
            self.link
                .push(Record::InlineData {
                    engine: self.target,
                    words: prefix.into(),
                })
                .map_err(FrontError::Back)?;
        }
        self.write_register(LOAD_INLINE_DATA, last)
    }
    /// Applies a macro write to the mirror and sends it to the back when it
    /// changes state or runs an action.
    fn write_register(&mut self, offset: u32, value: u32) -> Result<(), FrontError> {
        // A Switch 2 class's WAIT_FOR_IDLE from a macro runs as the
        // pushbuffer's does, as the FIFO wait for idle.
        if offset == WAIT_FOR_IDLE && self.mirror.architecture() == GpuArchitecture::Ampere {
            self.link
                .push_write(Engine::Fifo, offset, value)
                .map_err(FrontError::Back)?;
            self.host_writes.wait_for_idle(self.link.written());
            return Ok(());
        }
        if self.mirror.macro_write(self.target, offset, value)? {
            self.link
                .push_write(self.target, offset, value)
                .map_err(FrontError::Back)?;
        }
        Ok(())
    }
    /// Lets the back issue and publish every earlier record, so that a
    /// tracked access waits for that work on the host GPU and sees what it
    /// wrote.
    fn sync_memory(&mut self) -> Result<(), FrontError> {
        self.flush_inline_data()?;
        self.link.sync_memory(None).map_err(FrontError::Back)
    }
    /// Sends the pending inline data run, then lets the back publish the
    /// earlier work that may write guest memory, so that a tracked read sees
    /// what it wrote.
    fn sync_memory_for_read(&mut self, read: MemoryRange) -> Result<(), FrontError> {
        self.flush_inline_data()?;
        let mirror = &*self.mirror;
        let context = self.context;
        self.link
            .sync_memory_for_read(
                read,
                |offset| mirror.stores_only(offset),
                || {
                    context.reports.pending_in(
                        &context.current_address_space(),
                        read.address,
                        read.size,
                    )
                },
            )
            .map_err(FrontError::Back)
    }
}
impl MacroDevice for FrontMacro<'_> {
    type Error = FrontError;
    fn write_inline_data(&mut self, words: &[u32]) -> Result<(), FrontError> {
        if self.batches_inline_data() {
            return self.queue_inline_data(words);
        }
        self.send_inline_data(words)
    }
    #[inline]
    fn read(&mut self, offset: u32) -> Result<u32, FrontError> {
        self.flush_inline_data()?;
        if self.target == Engine::Compute {
            return read_compute(self.link, offset);
        }
        read_mirror(self.mirror, self.link, self.target, offset)
    }
    #[inline]
    fn write(&mut self, offset: u32, value: u32) -> Result<(), FrontError> {
        if offset == LOAD_INLINE_DATA && self.batches_inline_data() {
            return self.queue_inline_data(&[value]);
        }
        self.flush_inline_data()?;
        self.write_register(offset, value)
    }
    fn supports_hle(&self, _: KnownMacro) -> bool {
        true
    }
    /// Sends the arguments first, so that a register the mirror resolves
    /// while it runs the macro is read before the back runs it.
    fn execute_hle(
        &mut self,
        kind: KnownMacro,
        index: u8,
        argument: u32,
        arguments: &mut VecDeque<MacroArgument>,
    ) -> Result<(), FrontError> {
        self.flush_inline_data()?;
        for &queued in arguments.iter() {
            self.link
                .push(Record::MacroArgument(queued))
                .map_err(FrontError::Back)?;
        }
        let mut mirror = HleMirror {
            target: self.target,
            mirror: self.mirror,
            link: self.link,
        };
        crate::macro_hle::execute_hle(kind, argument, arguments, &mut mirror)?;
        self.link
            .push(Record::MacroHle {
                target: self.target,
                index,
                kind,
                argument,
            })
            .map_err(FrontError::Back)
    }
    /// Reads once the back published the earlier records that may write
    /// guest memory and the counter reports they registered in the range
    /// wrote their values: the report consumers write guest memory after the
    /// back registers the reports.
    fn dma_read(&mut self, address: u64, words: &mut [u32]) -> Result<(), FrontError> {
        let read = MemoryRange::new(address, std::mem::size_of_val(words) as u64);
        self.sync_memory_for_read(read)?;
        let context = self.context;
        context
            .reports
            .flush_range(
                context,
                &context.current_address_space(),
                read.address,
                read.size,
            )
            .map_err(FrontError::Back)?;
        // Guest words are little-endian, as the x86-64 host.
        self.space
            .read_tracked(
                &context.memory.device_view(),
                address,
                bytemuck::cast_slice_mut(words),
            )
            .map_err(|error| ThreedError::gpu_access("macro DMA read")(error).into())
    }
    fn dma_write(&mut self, address: u64, words: &[u32]) -> Result<(), FrontError> {
        self.sync_memory()?;
        self.space
            .write(
                &self.context.memory.device_view(),
                address,
                bytemuck::cast_slice(words),
            )
            .map_err(|error| ThreedError::gpu_access("macro DMA write")(error).into())
    }
    /// Reads unread command words as the buffer's read would have: after
    /// the back applied a write that may reach them, then tracked.
    fn read_command(&mut self, address: u64, words: &mut [u32]) -> Result<(), FrontError> {
        self.flush_inline_data()?;
        let size = std::mem::size_of_val(words) as u64;
        if self
            .host_writes
            .may_reach(self.space, address, size, || self.link.consumed())
        {
            self.link
                .push(Record::FetchSync)
                .map_err(FrontError::Back)?;
            self.host_writes.fetch_sync(self.link.written());
            self.link.drain().map_err(FrontError::Back)?;
        }
        self.space
            .read_tracked(
                &self.context.memory.device_view(),
                address,
                bytemuck::cast_slice_mut(words),
            )
            .map_err(|error| ThreedError::gpu_access("command buffer read")(error).into())
    }
    fn read_data_ram(&mut self, word: u16) -> Result<u32, FrontError> {
        self.flush_inline_data()?;
        self.link.read_data_ram(word).map_err(FrontError::Back)
    }
    /// The compute class keeps a symbolic value in the methods
    /// `macro_values::register_slot` names; the 3D class's mirror needs
    /// values.
    fn keeps_symbol(&self, offset: u32) -> bool {
        self.target == Engine::Compute && crate::macro_values::register_slot(offset).is_some()
    }
    fn write_symbol(&mut self, offset: u32, symbol: MacroSymbol) -> Result<(), FrontError> {
        self.flush_inline_data()?;
        self.link
            .push(Record::SymbolicWrite {
                engine: self.target,
                offset,
                symbol,
            })
            .map_err(FrontError::Back)
    }
    fn store_symbol(&mut self, word: u16, symbol: MacroSymbol) -> Result<(), FrontError> {
        self.flush_inline_data()?;
        self.link
            .push(Record::StoreSymbol { word, symbol })
            .map_err(FrontError::Back)
    }
}

/// A recognized macro run on the mirror for its register changes. It cannot
/// read guest memory or the buffer cache, and answers that the buffer is
/// unmodified and memory holds zero: no recognized macro's register writes
/// depend on those answers. Scalar writes use the ordinary macro path;
/// typed operations update only known registers. A read must not depend on
/// a preceding write the mirror cannot resolve, since the back has not run
/// the macro yet. HLE macros read registers before changing them.
struct HleMirror<'a> {
    target: Engine,
    mirror: &'a mut RegisterMirror,
    link: &'a mut Link,
}
impl MacroDevice for HleMirror<'_> {
    type Error = FrontError;
    fn read(&mut self, offset: u32) -> Result<u32, FrontError> {
        read_mirror(self.mirror, self.link, self.target, offset)
    }
    fn write(&mut self, offset: u32, value: u32) -> Result<(), FrontError> {
        self.mirror.macro_write(self.target, offset, value)?;
        Ok(())
    }
}
impl HleDevice for HleMirror<'_> {
    fn set_shader_offset(&mut self, stage: u32, offset: u32) -> Result<(), FrontError> {
        let write = threed_registers::shader_offset_write(stage, offset)?;
        Ok(self.mirror.write_threed_registers([write])?)
    }
    fn set_uniform_buffer(
        &mut self,
        size: u32,
        address: u64,
        offset: Option<u32>,
    ) -> Result<(), FrontError> {
        let writes = threed_registers::uniform_buffer_writes(size, address, offset);
        Ok(self.mirror.write_threed_registers(writes)?)
    }
    fn set_index_buffer(&mut self, address: u64, index_type: u32) -> Result<(), FrontError> {
        let writes = threed_registers::index_buffer_writes(address, index_type);
        Ok(self.mirror.write_threed_registers(writes)?)
    }
    fn set_blend_enable(&mut self, values: [u32; 8]) -> Result<(), FrontError> {
        let writes = threed_registers::blend_enable_writes(values);
        Ok(self.mirror.write_threed_registers(writes)?)
    }
    fn set_color_masks(&mut self, values: [u32; 8]) -> Result<(), FrontError> {
        Ok(self.mirror.set_color_masks(values)?)
    }
    fn clear(&mut self, _: u32, _: u32) -> Result<(), FrontError> {
        Ok(())
    }
    fn draw(&mut self, _: GuestDraw, _: u32) -> Result<(), FrontError> {
        Ok(())
    }
    fn buffer_modified(&mut self, _: u64, _: u64) -> Result<bool, FrontError> {
        Ok(false)
    }
    fn read_memory(&mut self, _: u64) -> Result<u32, FrontError> {
        Ok(0)
    }
}
