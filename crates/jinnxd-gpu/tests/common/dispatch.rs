//! A queue owner that hands every class method of every channel to one
//! function as a `Method`. Each channel's buffers go through its
//! `ChannelProcessor`, and parked buffers go back to the queue, as the
//! executor's do; the processors of one run start afresh, so tests submit
//! whole packets.
use crate::{
    ChannelClasses, ChannelContext, ChannelError, ChannelId, CommandWords, Engine, GpuRuntime,
    HostSyncFlags, MacroCall,
    channel::{self, ChannelProcessor, FifoClasses, QueueOwner},
    test_support::command_words,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Duration,
};

/// A runtime with its queue's consumer, which every pass of a test takes in
/// turn; clones share both.
#[derive(Clone)]
pub struct Dispatcher {
    runtime: GpuRuntime,
    owner: Arc<Mutex<QueueOwner>>,
    architecture: crate::GpuArchitecture,
}
impl Dispatcher {
    pub fn new(queue: (GpuRuntime, QueueOwner)) -> Self {
        Self::with_architecture(queue, crate::GpuArchitecture::Maxwell)
    }
    /// A dispatcher whose channels decode the FIFO class of `architecture`.
    pub fn with_architecture(
        (runtime, owner): (GpuRuntime, QueueOwner),
        architecture: crate::GpuArchitecture,
    ) -> Self {
        Self {
            runtime,
            owner: Arc::new(Mutex::new(owner)),
            architecture,
        }
    }
}
impl std::ops::Deref for Dispatcher {
    type Target = GpuRuntime;
    fn deref(&self) -> &GpuRuntime {
        &self.runtime
    }
}

/// A class method decoded from the command stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method<'a> {
    Write {
        engine: Engine,
        byte_offset: u32,
        value: u32,
    },
    Macro(MacroCall),
    InlineData {
        engine: Engine,
        words: &'a [u32],
    },
    UniformBufferData {
        words: &'a [u32],
    },
    FlushUniformBuffer,
    SyncpointIncrement {
        id: u32,
    },
    /// The host sync a FIFO signal held behind counter reports publishes.
    HostSync {
        flags: HostSyncFlags,
    },
}

/// How a run ended: the queue ran empty, or an interrupt left buffers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Idle,
    Interrupted,
}

struct Channel<'a, F> {
    dispatch: &'a mut F,
    id: ChannelId,
    context: &'a ChannelContext,
}

impl<F> Channel<'_, F>
where
    F: FnMut(ChannelId, &ChannelContext, Method<'_>) -> Result<(), ChannelError>,
{
    fn call(&mut self, method: Method<'_>) -> Result<(), ChannelError> {
        (self.dispatch)(self.id, self.context, method)
    }
}

impl<F> ChannelClasses for Channel<'_, F>
where
    F: FnMut(ChannelId, &ChannelContext, Method<'_>) -> Result<(), ChannelError>,
{
    fn write(&mut self, engine: Engine, byte_offset: u32, value: u32) -> Result<(), ChannelError> {
        self.call(Method::Write {
            engine,
            byte_offset,
            value,
        })
    }
    fn call_macro(&mut self, call: MacroCall) -> Result<(), ChannelError> {
        self.call(Method::Macro(call))
    }
    fn load_inline_data(
        &mut self,
        engine: Engine,
        words: CommandWords<'_>,
    ) -> Result<(), ChannelError> {
        let words = command_words(words);
        self.call(Method::InlineData {
            engine,
            words: &words,
        })
    }
    fn constant_buffer_update(&mut self, words: CommandWords<'_>) -> Result<(), ChannelError> {
        let words = command_words(words);
        self.call(Method::UniformBufferData { words: &words })
    }
    fn flush_ubo_dirty(&mut self) -> Result<(), ChannelError> {
        self.call(Method::FlushUniformBuffer)
    }
}

/// The FIFO operations run as the executor runs them, with a held signal's
/// host sync passed on as a method.
impl<F> FifoClasses for Channel<'_, F>
where
    F: FnMut(ChannelId, &ChannelContext, Method<'_>) -> Result<(), ChannelError>,
{
    fn drain(&mut self) -> Result<(), ChannelError> {
        Ok(())
    }
    fn wait_ended(
        &mut self,
        _acquire: Option<crate::semaphore::SemaphoreAcquire>,
    ) -> Result<(), ChannelError> {
        channel::end_wait(self.context);
        Ok(())
    }
    fn syncpoint_increment(&mut self, id: u32) -> Result<(), ChannelError> {
        self.call(Method::SyncpointIncrement { id })?;
        let held = channel::increment_syncpoint(self.context, id)?;
        self.held_signal(held)
    }
    fn semaphore(&mut self, semaphore: channel::FifoSemaphore) -> Result<(), ChannelError> {
        let held = channel::run_semaphore(self.context, semaphore)?;
        self.held_signal(held)
    }
    // Methods run as they are decoded, so nothing is left to order.
    fn host_wait_for_idle(&mut self) {}
    fn acquire_met(
        &mut self,
        acquire: crate::semaphore::SemaphoreAcquire,
    ) -> Result<bool, ChannelError> {
        let space = self.context.read_view();
        self.context.watch_acquire(&space, acquire)?;
        self.context.acquire_met(&space, acquire)
    }
}

impl<F> Channel<'_, F>
where
    F: FnMut(ChannelId, &ChannelContext, Method<'_>) -> Result<(), ChannelError>,
{
    fn held_signal(&mut self, held: bool) -> Result<(), ChannelError> {
        if !held {
            return Ok(());
        }
        self.call(Method::HostSync {
            flags: HostSyncFlags::HELD_SIGNAL,
        })
    }
}

/// A command-queue pass with one dispatch function.
pub trait RunMethods {
    fn run_methods(
        &self,
        dispatch: impl FnMut(ChannelId, &ChannelContext, Method<'_>) -> Result<(), ChannelError>,
    ) -> Result<Pass, ChannelError>;
}

impl RunMethods for Dispatcher {
    fn run_methods(
        &self,
        mut dispatch: impl FnMut(ChannelId, &ChannelContext, Method<'_>) -> Result<(), ChannelError>,
    ) -> Result<Pass, ChannelError> {
        let mut owner = self.owner.lock().unwrap();
        let mut processors = BTreeMap::new();
        let mut words = Vec::new();
        owner.begin_dispatch()?;
        // Without a back, no fetch waits for one.
        while let Some(next) = owner.next_buffer(|| u64::MAX)? {
            let channel::Next::Buffer(id, buffer) = next else {
                unreachable!("only the native front parks a fetch on the back");
            };
            if let std::collections::btree_map::Entry::Vacant(e) = processors.entry(id) {
                let Ok(context) = self.channel_context(id) else {
                    continue;
                };
                e.insert((context, ChannelProcessor::new(self.architecture)));
            }
            let (context, processor) = processors.get_mut(&id).unwrap();
            let space = context.read_view();
            let parked = processor.process(
                context,
                &space,
                &buffer,
                true,
                &mut words,
                Channel {
                    dispatch: &mut dispatch,
                    id,
                    context,
                },
            )?;
            if let Some(parked) = parked {
                owner.park(id, parked)?;
            }
        }
        drop(owner);
        Ok(if self.wait_for_commands(Duration::ZERO) {
            Pass::Interrupted
        } else {
            Pass::Idle
        })
    }
}
