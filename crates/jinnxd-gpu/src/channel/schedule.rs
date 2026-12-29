//! Which channel's command buffer the GPU front end runs next.
//!
//! Each channel keeps its own queue, and every buffer has its place in the
//! order of submission across channels. The front end runs the buffers in
//! that order, switching channels at buffer boundaries. A channel whose
//! buffer waits on a syncpoint that has not been reached, or on a semaphore
//! acquire that has not succeeded, is parked: the rest of the buffer stays
//! at the head of its queue, the channel's later buffers wait behind it, and
//! the other channels' buffers run, later ones included, since the console
//! runs other channels while one waits. A channel whose next fetch waits for
//! the back to apply Host writes it must see is parked too, but the console
//! does not wait there: every buffer submitted after it waits as well, so
//! that no channel's later work overtakes it.
use super::{ChannelId, CommandBuffer};
use crate::SyncpointManager;
use crate::command::Wait;
use crate::semaphore::{AcquireTarget, SemaphoreAcquire};
use crate::synchronization::syncpoint_reached;
use std::collections::{BTreeMap, TryReserveError, VecDeque};

struct ChannelQueue {
    channel: ChannelId,
    buffers: VecDeque<CommandBuffer>,
    /// Set while the buffer at the head of `buffers` is parked.
    parked: Option<Wait>,
}

/// The queues of open channels, and of channels closed during the current
/// dispatch pass, whose buffers still run in that pass.
#[derive(Default)]
pub(super) struct Schedule {
    /// In channel order, which is opening order.
    queues: Vec<ChannelQueue>,
    /// Buffers in all queues, parked ones included.
    queued: usize,
    /// Buffers in the queues of parked channels.
    parked_buffers: usize,
    /// Parked channels.
    parked: usize,
    /// The submission order the next queued buffer takes.
    next_order: u64,
}
/// Room reserved in one channel's queue.
pub(super) struct Appender<'a> {
    queue: &'a mut ChannelQueue,
    queued: &'a mut usize,
    parked_buffers: &'a mut usize,
    next_order: &'a mut u64,
}
impl Appender<'_> {
    /// Appends the buffers the reservation made room for, in submission
    /// order after every buffer queued before.
    pub(super) fn append(self, buffers: impl ExactSizeIterator<Item = CommandBuffer>) {
        let count = buffers.len();
        let next_order = self.next_order;
        self.queue.buffers.extend(buffers.map(|mut buffer| {
            buffer.order = *next_order;
            *next_order += 1;
            buffer
        }));
        *self.queued += count;
        if self.queue.parked.is_some() {
            *self.parked_buffers += count;
        }
    }
}
impl Schedule {
    /// Adds the queue of a channel opened after every channel with a queue.
    pub(super) fn open(&mut self, channel: ChannelId) -> Result<(), TryReserveError> {
        debug_assert!(self.queues.last().is_none_or(|last| last.channel < channel));
        self.queues.try_reserve(1)?;
        self.queues.push(ChannelQueue {
            channel,
            buffers: VecDeque::new(),
            parked: None,
        });
        Ok(())
    }
    /// Reserves room for `count` more buffers of `channel`; `append` then
    /// adds them.
    pub(super) fn reserve(
        &mut self,
        channel: ChannelId,
        count: usize,
    ) -> Result<Appender<'_>, TryReserveError> {
        let index = self.index(channel);
        let queue = &mut self.queues[index];
        queue.buffers.try_reserve(count)?;
        Ok(Appender {
            queue,
            queued: &mut self.queued,
            parked_buffers: &mut self.parked_buffers,
            next_order: &mut self.next_order,
        })
    }
    /// Whether any buffer is queued or parked.
    pub(super) fn has_work(&self) -> bool {
        self.queued != 0
    }
    pub(super) fn has_parked(&self) -> bool {
        self.parked != 0
    }
    /// The number of parked channels.
    pub(super) fn parked_count(&self) -> usize {
        self.parked
    }
    /// Buffers of channels other than `channel` that are queued on channels
    /// that are not parked: the buffers that run next, including those held
    /// behind another channel's fetch sync until the back applies it. The
    /// back may end a buffer of a channel whose queue a later pass dropped;
    /// such a channel has none of its own.
    pub(super) fn runnable_except(&self, channel: ChannelId) -> usize {
        match self
            .queues
            .binary_search_by_key(&channel, |queue| queue.channel)
        {
            Ok(index) => self.runnable_except_queue(&self.queues[index]),
            Err(_) => self.queued - self.parked_buffers,
        }
    }
    fn runnable_except_queue(&self, queue: &ChannelQueue) -> usize {
        let own = match queue.parked {
            Some(_) => 0,
            None => queue.buffers.len(),
        };
        self.queued - self.parked_buffers - own
    }
    /// Drops the queues of channels that are no longer open.
    pub(super) fn drop_closed<T>(&mut self, open: &BTreeMap<ChannelId, T>) {
        if self
            .queues
            .iter()
            .all(|queue| open.contains_key(&queue.channel))
        {
            return;
        }
        let Self {
            queues,
            queued,
            parked_buffers,
            parked,
            ..
        } = self;
        queues.retain(|queue| {
            let keep = open.contains_key(&queue.channel);
            if !keep {
                *queued -= queue.buffers.len();
                if queue.parked.is_some() {
                    *parked_buffers -= queue.buffers.len();
                    *parked -= 1;
                }
            }
            keep
        });
    }
    pub(super) fn clear(&mut self) {
        for queue in &mut self.queues {
            queue.buffers.clear();
            queue.parked = None;
        }
        self.queued = 0;
        self.parked_buffers = 0;
        self.parked = 0;
    }
    /// Puts a parked buffer back at the head of its channel's queue, which it
    /// was taken from in this pass, so the queue has room for it.
    pub(super) fn park(&mut self, channel: ChannelId, buffer: CommandBuffer, wait: Wait) {
        let index = self.index(channel);
        let queue = &mut self.queues[index];
        queue.buffers.push_front(buffer);
        queue.parked = Some(wait);
        let buffers = queue.buffers.len();
        self.queued += 1;
        self.parked_buffers += buffers;
        self.parked += 1;
    }
    /// Unparks channels whose syncpoint reached the threshold, whose
    /// acquire of a syncpoint succeeds, or whose fetch sync the back has
    /// applied; `consumed` is the ring position before which it applied
    /// every record. Acquires of memory are left to `unpark`, since reading
    /// guest memory may wait for the back.
    pub(super) fn unpark_ready(
        &mut self,
        syncpoints: &SyncpointManager,
        consumed: &mut impl FnMut() -> u64,
    ) {
        let value = |id| {
            syncpoints
                .value(id)
                .expect("a parked wait's syncpoint was read when it parked")
        };
        for index in 0..self.queues.len() {
            let ready = match self.queues[index].parked {
                Some(Wait::Syncpoint(wait)) => syncpoint_reached(value(wait.id), wait.threshold),
                Some(Wait::Semaphore(SemaphoreAcquire {
                    target: AcquireTarget::Syncpoint(id),
                    payload,
                    width,
                    condition,
                })) => condition.is_met(width, value(id).into(), payload),
                Some(Wait::FetchSync(position)) => consumed() >= position,
                _ => false,
            };
            if ready {
                self.unpark_queue(index);
            }
        }
    }
    /// Unparks `channel` when it is parked on an acquire of memory.
    pub(super) fn unpark(&mut self, channel: ChannelId) {
        let Ok(index) = self
            .queues
            .binary_search_by_key(&channel, |queue| queue.channel)
        else {
            return;
        };
        if matches!(self.queues[index].parked, Some(Wait::Semaphore(_))) {
            self.unpark_queue(index);
        }
    }
    /// Ends the wait of `channel` when it is parked on an acquire of memory
    /// whose read failed: its parked buffer is dropped.
    pub(super) fn fail(&mut self, channel: ChannelId) {
        let Ok(index) = self
            .queues
            .binary_search_by_key(&channel, |queue| queue.channel)
        else {
            return;
        };
        if matches!(self.queues[index].parked, Some(Wait::Semaphore(_))) {
            self.unpark_queue(index);
            self.queues[index].buffers.pop_front();
            self.queued -= 1;
        }
    }
    fn unpark_queue(&mut self, index: usize) {
        let queue = &mut self.queues[index];
        queue.parked = None;
        self.parked_buffers -= queue.buffers.len();
        self.parked -= 1;
    }
    /// The earliest ring position a parked channel's fetch sync ends at.
    pub(super) fn first_fetch_sync(&self) -> Option<u64> {
        self.queues
            .iter()
            .filter_map(|queue| match queue.parked {
                Some(Wait::FetchSync(position)) => Some(position),
                _ => None,
            })
            .min()
    }
    /// The channels parked on an acquire of memory, with the acquire.
    pub(super) fn memory_acquires(
        &self,
    ) -> impl Iterator<Item = (ChannelId, SemaphoreAcquire)> + '_ {
        self.queues.iter().filter_map(|queue| match queue.parked {
            Some(Wait::Semaphore(
                acquire @ SemaphoreAcquire {
                    target: AcquireTarget::Memory(_),
                    ..
                },
            )) => Some((queue.channel, acquire)),
            _ => None,
        })
    }
    /// The waits of parked channels, with their closed state given by `open`.
    pub(super) fn parked_waits<'a, T>(
        &'a self,
        open: &'a BTreeMap<ChannelId, T>,
    ) -> impl Iterator<Item = (Wait, bool)> + 'a {
        self.queues.iter().filter_map(|queue| {
            queue
                .parked
                .map(|parked| (parked, !open.contains_key(&queue.channel)))
        })
    }
    /// Takes the next buffer to run: the earliest submitted head of a
    /// runnable channel, unless a buffer parked on a fetch sync was submitted
    /// before it. `None` when no buffer can run.
    #[inline]
    pub(super) fn next(&mut self) -> Option<(ChannelId, CommandBuffer)> {
        let mut runnable: Option<(usize, u64)> = None;
        let mut fetch_sync = u64::MAX;
        for (index, queue) in self.queues.iter().enumerate() {
            let Some(order) = queue.buffers.front().map(|buffer| buffer.order) else {
                continue;
            };
            match queue.parked {
                None if runnable.is_none_or(|(_, earliest)| order < earliest) => {
                    runnable = Some((index, order));
                }
                Some(Wait::FetchSync(_)) => fetch_sync = fetch_sync.min(order),
                _ => {}
            }
        }
        let (index, order) = runnable?;
        if fetch_sync < order {
            return None;
        }
        let queue = &mut self.queues[index];
        let buffer = queue.buffers.pop_front()?;
        self.queued -= 1;
        Some((queue.channel, buffer))
    }
    /// The index of a channel that is open or was closed during this pass;
    /// both keep their queue.
    fn index(&self, channel: ChannelId) -> usize {
        self.queues
            .binary_search_by_key(&channel, |queue| queue.channel)
            .expect("an open channel keeps its queue until the pass after it closes")
    }
}
