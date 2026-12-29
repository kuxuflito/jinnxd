//! What the GPU front tells the back: one plain-data record per action, in
//! the order of the command stream.
use crate::channel::FifoSemaphore;
use crate::{ChannelId, CommandWords, Engine, KnownMacro, MacroArgument, MacroSymbol};
use jinnxd_memory::MemoryRange;

#[derive(Clone, Copy)]
pub(super) enum Record<'a> {
    /// The following records belong to channel `id`, which the back opened.
    EnterChannel(ChannelId),
    /// Channel `id` was destroyed; its engines and texture pools go.
    CloseChannel(ChannelId),
    /// A command buffer, or the rest of a parked one, begins.
    BufferBegin,
    /// A syncpoint wait or Host acquire parked the buffer.
    BufferPark,
    /// The buffer ended: pending uniform updates are flushed.
    BufferEnd,
    /// A register write of a method or a macro.
    Write {
        engine: Engine,
        offset: u32,
        value: u32,
    },
    /// Consecutive inline words for the 3D, compute or inline engine.
    InlineData {
        engine: Engine,
        words: CommandWords<'a>,
    },
    /// Consecutive uniform buffer update words.
    UniformData(CommandWords<'a>),
    /// One argument of the next recognized macro.
    MacroArgument(MacroArgument),
    /// A recognized macro, run with the arguments before it.
    MacroHle {
        target: Engine,
        index: u8,
        kind: KnownMacro,
        argument: u32,
    },
    /// A macro ended: the draws it deferred are issued.
    MacroEnd { target: Engine, index: u8 },
    /// FIFO syncpoint increment of syncpoint `id`.
    SyncpointIncrement(u32),
    /// A FIFO syncpoint wait or Host acquire ended, with the CPU address of
    /// the acquire's semaphore, none for a syncpoint wait.
    WaitEnded(Option<u64>),
    /// A FIFO semaphore operation.
    Semaphore(FifoSemaphore),
    /// The front is about to read command words that the work before may
    /// have written to guest memory.
    FetchSync,
    /// A semaphore acquire read a value that does not meet it: the work
    /// before is published for the repeated read with an ordered host sync
    /// (`HostSyncFlags::ORDERED`), which leaves its recording open until
    /// something waits for the sync, the recording's next submission, or
    /// the host GPU having nothing else of its queue to run.
    AcquireSync,
    /// A macro DMA method is about to read or write guest memory: the work
    /// before it is issued and published. `read` is the range a read
    /// covers, `None` for a write. The recording is submitted for pending
    /// counter reports only when one may write the read range; a write
    /// always submits.
    DmaSync { read: Option<MemoryRange> },
    /// A macro stored a symbolic value in data RAM word `word`: its home in
    /// the channel's macro value buffer receives the value.
    StoreSymbol { word: u16, symbol: MacroSymbol },
    /// A macro wrote a symbolic value to a method that keeps it symbolic.
    SymbolicWrite {
        engine: Engine,
        offset: u32,
        symbol: MacroSymbol,
    },
}

impl Record<'_> {
    /// Whether the back may write guest memory when it applies the record,
    /// itself or through the work it issues; `stores_only(offset)` tells
    /// whether a 3D write to `offset` only stores its value. Records that
    /// change only registers or the buffer state write none, nor do the
    /// syncs, which publish earlier work. Entering a channel counts as a
    /// write: a memory sync publishes the work the current channel holds
    /// back, such as a deferred draw, and not the other channels'.
    pub(super) fn may_write_memory(&self, stores_only: impl FnOnce(u32) -> bool) -> bool {
        match *self {
            Self::Write {
                engine: Engine::Threed,
                offset,
                ..
            } => !stores_only(offset),
            Self::BufferBegin
            | Self::BufferPark
            | Self::BufferEnd
            | Self::MacroArgument(_)
            | Self::SyncpointIncrement(_)
            | Self::WaitEnded(_)
            | Self::FetchSync
            | Self::AcquireSync
            | Self::DmaSync { .. } => false,
            Self::Write { .. }
            | Self::EnterChannel(_)
            | Self::CloseChannel(_)
            | Self::InlineData { .. }
            | Self::UniformData(_)
            | Self::MacroHle { .. }
            | Self::MacroEnd { .. }
            | Self::Semaphore(_)
            | Self::StoreSymbol { .. }
            | Self::SymbolicWrite { .. } => true,
        }
    }
}
