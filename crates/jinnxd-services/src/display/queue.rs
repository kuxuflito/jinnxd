//! One producer/consumer state machine owns 64 buffer slots.
use super::{
    buffer::{AndroidFence, GraphicBuffer, QueueInput},
    pacing::Pacing,
    parcel::{Reader, Writer, fault},
};
use crate::nv::NvDriver;
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::{ReadableEvent, WritableEvent, event_pair};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex, MutexGuard,
        atomic::{AtomicU64, Ordering},
    },
};
const BAD: i32 = -22;
/// The status of a dequeue that may not wait while no slot is free.
const WOULD_BLOCK: i32 = -11;
/// The `IGraphicBufferProducer` transaction code of `DequeueBuffer`.
pub(super) const DEQUEUE_BUFFER: u32 = 3;
/// The `IGraphicBufferProducer` transaction code of `QueueBuffer`.
pub(super) const QUEUE_BUFFER: u32 = 7;
const NO_INIT: i32 = -19;
const INVALID: i32 = -37;
#[derive(Clone, Copy, Default, Eq, PartialEq)]
enum State {
    #[default]
    Free,
    Dequeued,
    Queued,
    Acquired,
}
impl State {
    fn name(self) -> &'static str {
        match self {
            Self::Free => "Free",
            Self::Dequeued => "Dequeued",
            Self::Queued => "Queued",
            Self::Acquired => "Acquired",
        }
    }
}
fn transaction_name(code: u32) -> String {
    const NAMES: [&str; 17] = [
        "RequestBuffer",
        "SetBufferCount",
        "DequeueBuffer",
        "DetachBuffer",
        "DetachNextBuffer",
        "AttachBuffer",
        "QueueBuffer",
        "CancelBuffer",
        "Query",
        "Connect",
        "Disconnect",
        "SetSidebandStream",
        "AllocateBuffers",
        "SetPreallocatedBuffer",
        "Reserved15",
        "GetBufferInfo",
        "GetBufferHistory",
    ];
    code.checked_sub(1)
        .and_then(|i| NAMES.get(i as usize))
        .map_or_else(|| code.to_string(), |name| (*name).to_owned())
}
/// Names producer status flags and consumer errors for logging.
fn status_name(status: i32) -> String {
    match status {
        0 => "Success",
        -11 => "WouldBlock",
        -12 => "NoMemory",
        -16 => "Busy",
        -19 => "NoInit",
        -22 => "BadValue",
        -37 => "InvalidOperation",
        1 => "BufferNeedsReallocation",
        2 => "ReleaseAllBuffers",
        3 => "PresentLater",
        other => return other.to_string(),
    }
    .to_owned()
}
fn pixel_format_name(format: u32) -> String {
    const NAMES: [&str; 8] = [
        "Unknown", "Rgba8888", "Rgbx8888", "Rgb888", "Rgb565", "Bgra8888", "Rgba5551", "Rgba4444",
    ];
    NAMES
        .get(format as usize)
        .map_or_else(|| format.to_string(), |name| (*name).to_owned())
}
#[derive(Clone, Default)]
struct Slot {
    buffer: Option<GraphicBuffer>,
    state: State,
    requested: bool,
    acquired: bool,
    cleanup: bool,
    attached: bool,
    preallocated: bool,
    number: u64,
    fence: AndroidFence,
    queue_time: i64,
    present_time: i64,
}
#[derive(Clone)]
pub(super) struct Item {
    pub slot: usize,
    pub buffer: GraphicBuffer,
    pub number: u64,
    pub input: QueueInput,
    pub(super) host_driver_fence: Option<u64>,
    droppable: bool,
    acquired_before: bool,
}
#[derive(Clone, Copy, Default)]
struct History {
    number: u64,
    queued: i64,
    presented: i64,
    state: u32,
}
struct Queue {
    slots: [Slot; 64],
    items: VecDeque<Item>,
    consumer_buffers: [Option<GraphicBuffer>; 64],
    consumer_numbers: [u64; 64],
    history: [History; 8],
    history_position: u32,
    override_count: usize,
    cached_count: usize,
    default_count: usize,
    width: u32,
    height: u32,
    format: u32,
    asynchronous: bool,
    cannot_block: bool,
    has_queued: bool,
    abandoned: bool,
    active: bool,
    api: u32,
    counter: u64,
}
impl Default for Queue {
    fn default() -> Self {
        Self {
            slots: std::array::from_fn(|_| Slot::default()),
            items: VecDeque::new(),
            consumer_buffers: std::array::from_fn(|_| None),
            consumer_numbers: [0; 64],
            history: [History::default(); 8],
            history_position: 0,
            override_count: 0,
            cached_count: 0,
            default_count: 2,
            width: 1,
            height: 1,
            format: 1,
            asynchronous: false,
            cannot_block: false,
            has_queued: false,
            abandoned: false,
            active: true,
            api: 0,
            counter: 0,
        }
    }
}
impl Queue {
    fn minimum(&self, asynchronous: bool) -> usize {
        if !self.asynchronous {
            0
        } else if self.cannot_block || asynchronous {
            2
        } else {
            1
        }
    }
    fn maximum(&self, asynchronous: bool) -> usize {
        if self.override_count != 0 {
            return self.override_count;
        }
        let mut max = self.default_count.max(self.minimum(asynchronous));
        let first = max;
        for i in first..64 {
            if matches!(self.slots[i].state, State::Queued | State::Dequeued) {
                max = i + 1;
            }
        }
        max
    }
    fn owned(&self, slot: i32) -> Option<usize> {
        let index = usize::try_from(slot).ok().filter(|&i| i < 64)?;
        let state = self.slots[index].state;
        if state != State::Dequeued {
            log::error!(
                target: "SurfaceFlinger",
                "IsOwnedByProducerLocked: Slot {slot} is not owned by the producer (state = {})",
                state.name()
            );
            return None;
        }
        Some(index)
    }
    fn free(&mut self, i: usize) {
        let slot = &mut self.slots[i];
        slot.buffer = None;
        if slot.state == State::Acquired {
            slot.cleanup = true;
        }
        slot.state = State::Free;
        slot.number = u32::MAX as u64;
        slot.acquired = false;
        slot.fence.count = 0;
    }
    fn free_all(&mut self) {
        self.has_queued = false;
        for i in 0..64 {
            self.free(i);
        }
    }
    fn tracking(&self, item: &Item) -> bool {
        self.slots[item.slot]
            .buffer
            .as_ref()
            .is_some_and(|b| b.surface_handle() == item.buffer.surface_handle())
    }
    fn release_consumer_caches(&mut self) {
        let mut mask = 0u64;
        for (i, slot) in self.slots.iter().enumerate() {
            if !slot.acquired {
                mask |= 1u64 << i;
            }
        }
        for (i, item) in self.items.iter().enumerate() {
            if item.acquired_before {
                mask &= !1u64.wrapping_shl(i as u32);
            }
        }
        for (i, buffer) in self.consumer_buffers.iter_mut().enumerate() {
            if mask & (1u64 << i) != 0 {
                *buffer = None;
            }
        }
    }
    fn output(&self, out: &mut Writer, transform: u32, number: u64) {
        out.u32(self.width);
        out.u32(self.height);
        out.u32(transform);
        out.u32(self.items.len() as u32);
        if transform & 0x20 != 0 {
            out.u64(number);
        }
    }
}
pub(super) struct BufferQueue {
    owner: u64,
    host_driver_fences: [AtomicU64; 64],
    nv: Arc<NvDriver>,
    /// The compositor clock; a queued frame wakes it.
    pacing: Arc<Pacing>,
    state: Mutex<Queue>,
    changed: Condvar,
    free_read: ReadableEvent,
    free_write: WritableEvent,
    frame_write: WritableEvent,
    ticks: crate::system::time::TickSource,
    statistics: Arc<jinnxd_common::statistics::PerformanceStatistics>,
}
impl BufferQueue {
    pub fn new(
        owner: u64,
        nv: Arc<NvDriver>,
        pacing: Arc<Pacing>,
        ticks: crate::system::time::TickSource,
        statistics: Arc<jinnxd_common::statistics::PerformanceStatistics>,
    ) -> Arc<Self> {
        let (free_read, free_write) = event_pair(&nv.scheduler_wake());
        let (_, frame_write) = event_pair(&nv.scheduler_wake());
        Arc::new(Self {
            owner,
            host_driver_fences: std::array::from_fn(|_| AtomicU64::new(0)),
            nv,
            pacing,
            state: Mutex::new(Queue::default()),
            changed: Condvar::new(),
            free_read,
            free_write,
            frame_write,
            ticks,
            statistics,
        })
    }
    /// Associates a host queue fence with the next queue transaction for this dequeued slot.
    pub(super) fn set_host_driver_fence(&self, slot: usize, value: u64) -> bool {
        let Some(fence) = self.host_driver_fences.get(slot) else {
            return false;
        };
        fence.store(value, Ordering::Release);
        true
    }
    pub fn free_event(&self) -> &ReadableEvent {
        &self.free_read
    }
    fn notify(&self, q: &Queue, asynchronous: bool) {
        let max = q.maximum(asynchronous);
        let mut free = false;
        let mut frame = false;
        if max > 1 {
            for slot in &q.slots[..max] {
                free |= slot.state == State::Free;
                frame |= slot.state == State::Queued;
            }
        }
        if free {
            self.free_write.signal();
        } else {
            self.free_write.clear();
        }
        if frame {
            self.frame_write.signal();
        } else {
            self.frame_write.clear();
        }
        self.changed.notify_all();
    }
    fn retain(&self, buffer: &GraphicBuffer) {
        for id in buffer.handles() {
            self.nv.retain_map(id);
        }
    }
    fn release(&self, buffer: &GraphicBuffer) {
        for id in buffer.handles() {
            self.nv.release_map(id);
        }
    }
    fn free_slot<'a>(
        &self,
        mut q: MutexGuard<'a, Queue>,
        asynchronous: bool,
    ) -> (MutexGuard<'a, Queue>, i32, i32) {
        let mut flags = 0;
        loop {
            if q.abandoned {
                return (q, -1, NO_INIT);
            }
            let max = q.maximum(asynchronous);
            if asynchronous && q.override_count != 0 && q.override_count < max {
                return (q, -1, BAD);
            }
            for i in max..q.cached_count {
                if q.slots[i].state == State::Free
                    && q.slots[i].buffer.is_some()
                    && !q.slots[i].preallocated
                {
                    q.free(i);
                    flags |= 2;
                }
            }
            let dequeued = q.slots[..max]
                .iter()
                .filter(|s| s.state == State::Dequeued)
                .count();
            let acquired = q.slots[..max]
                .iter()
                .filter(|s| s.state == State::Acquired)
                .count();
            if q.override_count == 0 && dequeued != 0 {
                return (q, -1, INVALID);
            }
            let undequeued = max as i32 - (dequeued as i32 + 1);
            if q.has_queued && undequeued < q.minimum(asynchronous) as i32 {
                log::error!(
                    target: "SurfaceFlinger",
                    "WaitForFreeSlotThenRelock: Min undequeued buffer count ({}) exceeded (dequeued = {dequeued} undequeued = {undequeued})",
                    q.minimum(asynchronous)
                );
                return (q, -1, INVALID);
            }
            let free = (0..max)
                .filter(|&i| q.slots[i].state == State::Free)
                .min_by_key(|&i| q.slots[i].number);
            if let Some(i) = free.filter(|_| q.items.len() <= max) {
                return (q, i as i32, flags);
            }
            if asynchronous || (q.cannot_block && acquired < 1) {
                self.notify(&q, asynchronous);
                return (q, -1, WOULD_BLOCK);
            }
            if !q.active {
                return (q, -1, flags);
            }
            q = self.changed.wait(q).unwrap();
        }
    }
    pub fn transact(
        &self,
        code: u32,
        reader: &mut Reader<'_>,
        out: &mut Writer,
        no_vsync: bool,
    ) -> Result<(), ServiceFault> {
        let status = match code {
            1 => {
                let slot = reader.i32()?;
                let mut q = self.state.lock().unwrap();
                let (status, buffer) = if q.abandoned {
                    (NO_INIT, None)
                } else if let Some(i) = q.owned(slot) {
                    q.slots[i].requested = true;
                    (0, q.slots[i].buffer.as_ref())
                } else {
                    (BAD, None)
                };
                out.strong(buffer.map(|b| b.0.as_slice()));
                out.i32(status);
                status
            }
            2 => {
                let count = reader.i32()?;
                let mut q = self.state.lock().unwrap();
                let status = if q.abandoned {
                    NO_INIT
                } else if count > 64 || q.slots.iter().any(|s| s.state == State::Dequeued) {
                    BAD
                } else if count == 0 {
                    q.override_count = 0;
                    self.changed.notify_all();
                    0
                } else if count < q.minimum(false) as i32 {
                    BAD
                } else {
                    let allocated = q.slots.iter().filter(|s| s.preallocated).count();
                    if allocated == 0 {
                        q.items.clear();
                        q.free_all();
                    }
                    if allocated == 0 || allocated >= count as usize {
                        q.override_count = count as usize;
                        self.changed.notify_all();
                        self.free_write.signal();
                        q.release_consumer_caches();
                    } else {
                        log::error!(
                            target: "SurfaceFlinger",
                            "SetBufferCount: Not enough buffers. Try with more pre-allocated buffers"
                        );
                    }
                    0
                };
                out.i32(status);
                status
            }
            3 => {
                let asynchronous = reader.boolean()?;
                let width = reader.u32()?;
                let height = reader.u32()?;
                let format = reader.u32()?;
                let usage = reader.u32()?;
                let mut fence = AndroidFence::default();
                let (slot, status) = if (width == 0) != (height == 0) {
                    (-1, BAD)
                } else {
                    let q = self.state.lock().unwrap();
                    let (mut q, i, mut status) = self.free_slot(q, asynchronous);
                    let mut result_slot = i;
                    if status >= 0 {
                        if i < 0 {
                            log::error!(
                                target: "SurfaceFlinger",
                                "DequeueBuffer: No available buffer slots"
                            );
                            status = -16;
                        } else {
                            let i = i as usize;
                            let format = if format == 0 { q.format } else { format };
                            let (width, height) = if width == 0 || height == 0 {
                                (q.width, q.height)
                            } else {
                                (width, height)
                            };
                            let s = &mut q.slots[i];
                            if !s.buffer.as_ref().is_some_and(|b| {
                                b.width() == width
                                    && b.height() == height
                                    && b.format() == format
                                    && b.usage() & usage == usage
                            }) {
                                if s.preallocated
                                    && let Some(buffer) = &s.buffer
                                {
                                    log::error!(
                                        target: "SurfaceFlinger",
                                        "DequeueBuffer: Preallocated buffer mismatch - slot {i}\navailable: Width = {} Height = {} Format = {} Usage = {:x} requested: Width = {width} Height = {height} Format = {} Usage = {usage:x}",
                                        buffer.width(),
                                        buffer.height(),
                                        pixel_format_name(buffer.format()),
                                        buffer.usage(),
                                        pixel_format_name(format)
                                    );
                                }
                                status = if s.preallocated { NO_INIT } else { -12 };
                                result_slot = -1;
                            } else {
                                s.state = State::Dequeued;
                                fence = s.fence;
                                s.fence = AndroidFence::default();
                                s.queue_time = 0;
                                s.present_time = 0;
                                if s.attached {
                                    status |= 1;
                                }
                                q.cached_count = q.cached_count.max(i + 1);
                                self.notify(&q, asynchronous);
                            }
                        }
                    }
                    (result_slot, status)
                };
                out.i32(slot);
                out.strong(Some(&fence.encode()));
                out.i32(status);
                status
            }
            4 => {
                let i = reader.i32()?;
                let mut q = self.state.lock().unwrap();
                let status = if q.abandoned {
                    NO_INIT
                } else if let Some(i) = q.owned(i) {
                    if q.slots[i].requested {
                        q.free(i);
                        self.changed.notify_all();
                        0
                    } else {
                        log::error!(
                            target: "SurfaceFlinger",
                            "DetachBuffer: Slot {i} was detached without requesting a buffer"
                        );
                        BAD
                    }
                } else {
                    BAD
                };
                out.i32(status);
                status
            }
            5 => {
                let mut q = self.state.lock().unwrap();
                let mut fence = AndroidFence::default();
                let mut buffer = None;
                let status = if q.abandoned {
                    NO_INIT
                } else if let Some(i) = (0..64)
                    .filter(|&i| q.slots[i].state == State::Free && q.slots[i].buffer.is_some())
                    .min_by_key(|&i| q.slots[i].number)
                {
                    buffer = q.slots[i].buffer.clone();
                    fence = q.slots[i].fence;
                    q.free(i);
                    0
                } else {
                    -12
                };
                out.strong(buffer.as_ref().map(|b| b.0.as_slice()));
                out.strong(Some(&fence.encode()));
                out.i32(status);
                status
            }
            6 => {
                let buffer = if reader.boolean()? {
                    Some(GraphicBuffer::decode(reader.flattened(0x16c)?)?)
                } else {
                    None
                };
                let q = self.state.lock().unwrap();
                let (mut q, i, status) = self.free_slot(q, false);
                if status >= 0 && i >= 0 {
                    let i = i as usize;
                    q.cached_count = q.cached_count.max(i + 1);
                    q.slots[i].buffer = buffer;
                    q.slots[i].state = State::Dequeued;
                    q.slots[i].requested = true;
                    q.slots[i].fence = AndroidFence::default();
                }
                out.i32(i);
                let status = if status >= 0 && i < 0 {
                    log::error!(target: "SurfaceFlinger", "AttachBuffer: No available buffer slots");
                    -16
                } else {
                    status
                };
                out.i32(status);
                status
            }
            QUEUE_BUFFER => {
                let i = reader.i32()?;
                let input = QueueInput::decode(reader.flattened(0x54)?)?;
                let mut q = self.state.lock().unwrap();
                let mut transform = 0;
                let mut number = 0;
                let status = if !matches!(input.scaling, 0..=4) {
                    BAD
                } else if q.abandoned {
                    NO_INIT
                } else if let Some(i) = q.owned(i).filter(|&i| {
                    if !q.slots[i].requested {
                        log::error!(
                            target: "SurfaceFlinger",
                            "QueueBuffer: Slot {i} was queued without requesting a buffer"
                        );
                    }
                    q.slots[i].requested
                }) {
                    let buffer = q.slots[i]
                        .buffer
                        .clone()
                        .ok_or_else(|| fault("queued slot has no graphic buffer"))?;
                    let [l, t, r, b] = input.crop;
                    if [
                        l.max(0),
                        t.max(0),
                        r.min(buffer.width() as i32),
                        b.min(buffer.height() as i32),
                    ] != input.crop
                    {
                        BAD
                    } else {
                        q.counter = q.counter.wrapping_add(1);
                        let frame = q.counter;
                        let (ticks, frequency) = (self.ticks)();
                        if frequency == 0 {
                            return Err(fault("invalid display tick-source frequency"));
                        }
                        let time = ((u128::from(ticks) * 10_000_000 / u128::from(frequency)) as u64)
                            .wrapping_mul(100) as i64;
                        q.slots[i].fence = input.fence;
                        q.slots[i].state = State::Queued;
                        q.slots[i].number = frame;
                        q.slots[i].queue_time = time;
                        q.slots[i].present_time = 0;
                        let item = Item {
                            slot: i,
                            buffer,
                            number: frame,
                            input,
                            host_driver_fence: {
                                let value = self.host_driver_fences[i].swap(0, Ordering::AcqRel);
                                (value != 0).then_some(value)
                            },
                            droppable: q.cannot_block || input.asynchronous,
                            acquired_before: q.slots[i].acquired,
                        };
                        self.retain(&item.buffer);
                        q.history_position = q.history_position.wrapping_add(1) % 8;
                        let h = q.history_position as usize;
                        q.history[h] = History {
                            number: frame,
                            queued: time,
                            presented: 0,
                            state: 2,
                        };
                        if q.items.front().is_some_and(|f| f.droppable) {
                            if q.tracking(q.items.front().unwrap()) {
                                q.slots[i].state = State::Free;
                                q.slots[i].number = 0;
                            }
                            // Preserve guest-visible dequeue availability and map counts:
                            // retire the new slot when replacing a tracked droppable item,
                            // and keep the popped item's map reference.
                            q.items.pop_front();
                            q.items.push_front(item);
                        } else {
                            q.items.push_back(item);
                        }
                        self.statistics.record_game_frame();
                        q.has_queued = true;
                        self.notify(&q, input.asynchronous);
                        if input.sticky & 8 != 0 {
                            transform |= 0x20;
                            number = q.slots[i].number;
                        }
                        0
                    }
                } else {
                    BAD
                };
                if status == 0 {
                    q.output(out, transform, number);
                } else {
                    for _ in 0..4 {
                        out.u32(0);
                    }
                }
                out.i32(status);
                status
            }
            8 => {
                let i = reader.i32()?;
                let fence = AndroidFence::decode(reader.flattened(36)?)?;
                let mut q = self.state.lock().unwrap();
                if !q.abandoned
                    && let Some(i) = q.owned(i)
                {
                    q.slots[i].state = State::Free;
                    q.slots[i].number = 0;
                    q.slots[i].fence = fence;
                    self.changed.notify_all();
                    self.free_write.signal();
                }
                out.i32(0);
                0
            }
            9 => {
                let what = reader.u32()?;
                let q = self.state.lock().unwrap();
                let value = match what {
                    0 => Some(q.width as i32),
                    1 => Some(q.height as i32),
                    2 => Some(q.format as i32),
                    3 => Some(q.minimum(false) as i32),
                    9 => Some(i32::from(q.items.len() > 1)),
                    10 => Some(0),
                    12 => Some(q.maximum(true) as i32),
                    _ => None,
                };
                out.i32(if q.abandoned { 0 } else { value.unwrap_or(0) });
                let status = if q.abandoned {
                    NO_INIT
                } else if value.is_some() {
                    0
                } else {
                    BAD
                };
                out.i32(status);
                status
            }
            10 => {
                if reader.boolean()? {
                    return Err(fault("strong binder producer listener is not implemented"));
                }
                let api = reader.u32()?;
                let _controlled = reader.boolean()?;
                let mut q = self.state.lock().unwrap();
                let status = if q.abandoned {
                    NO_INIT
                } else if q.api != 0 || !(1..=4).contains(&api) {
                    BAD
                } else {
                    q.has_queued = false;
                    q.cannot_block = false;
                    q.api = api;
                    0
                };
                if status == 0 {
                    q.output(out, if no_vsync { 0x10 } else { 0 }, 0);
                } else {
                    for _ in 0..4 {
                        out.u32(0);
                    }
                }
                out.i32(status);
                status
            }
            11 => {
                let api = reader.u32()?;
                let mut q = self.state.lock().unwrap();
                let status = if q.abandoned {
                    0
                } else if (1..=4).contains(&api) && api == q.api {
                    q.items.clear();
                    q.free_all();
                    q.api = 0;
                    self.changed.notify_all();
                    self.free_write.signal();
                    self.frame_write.signal();
                    0
                } else {
                    BAD
                };
                out.i32(status);
                status
            }
            14 => {
                let i = reader.i32()?;
                let buffer = if reader.boolean()? {
                    Some(GraphicBuffer::decode(reader.flattened(0x16c)?)?)
                } else {
                    None
                };
                let mut q = self.state.lock().unwrap();
                if !(0..64).contains(&i) {
                    out.i32(BAD);
                    BAD
                } else {
                    let i = i as usize;
                    if q.slots[i].state == State::Queued
                        && let Some(b) = &q.slots[i].buffer
                    {
                        self.release(b);
                    }
                    let mut buffer = buffer;
                    if let Some(b) = buffer.as_mut() {
                        b.mask_usage(0);
                        q.width = b.width();
                        q.height = b.height();
                        q.format = b.format();
                    }
                    let s = &mut q.slots[i];
                    s.state = State::Free;
                    s.fence = AndroidFence::default();
                    s.requested = false;
                    s.acquired = false;
                    s.cleanup = false;
                    s.preallocated = buffer.is_some();
                    s.number = 0;
                    s.buffer = buffer;
                    q.override_count = q.slots.iter().filter(|s| s.preallocated).count();
                    q.asynchronous = false;
                    if q.slots.iter().all(|s| s.buffer.is_none()) {
                        q.items.clear();
                        q.free_all();
                        self.frame_write.signal();
                    }
                    self.changed.notify_all();
                    self.free_write.signal();
                    out.i32(0);
                    0
                }
            }
            17 => {
                let count = reader.i32()?;
                let q = self.state.lock().unwrap();
                if count <= 0 {
                    out.i32(BAD);
                    out.i32(0);
                    BAD
                } else {
                    let count = count.min(8) as u32;
                    out.i32(0);
                    out.u32(count);
                    for i in 0..count {
                        let h = q.history
                            [q.history_position.wrapping_sub(i.wrapping_mul(2)) as usize % 8];
                        out.u64(h.number);
                        out.u64(h.queued as u64);
                        out.u64(h.presented as u64);
                        out.u32(h.state);
                    }
                    0
                }
            }
            _ => {
                return Err(fault(
                    "graphic buffer producer transaction is not implemented",
                ));
            }
        };
        if code == QUEUE_BUFFER && status == 0 {
            self.pacing.queued();
        }
        // A dequeue that may not wait answers WouldBlock while no slot is free, which its caller
        // expects and retries after a slot frees.
        if status != 0 {
            let level = match (code, status) {
                (DEQUEUE_BUFFER, WOULD_BLOCK) => log::Level::Debug,
                _ => log::Level::Error,
            };
            log::log!(
                target: "SurfaceFlinger",
                level,
                "OnTransact: Error returned by transaction {}: {}",
                transaction_name(code),
                status_name(status)
            );
        }
        Ok(())
    }
    pub fn acquire(&self) -> Result<Option<Item>, i32> {
        let mut q = self.state.lock().unwrap();
        let acquired = q.slots[..q.cached_count]
            .iter()
            .filter(|s| s.state == State::Acquired)
            .count();
        if acquired > 1 {
            log::debug!(
                target: "SurfaceFlinger",
                "AcquireBuffer: Max acquired buffer count reached: {acquired} (max: 1)"
            );
            return Err(INVALID);
        }
        let Some(mut item) = q.items.pop_front() else {
            return Ok(None);
        };
        if q.tracking(&item) {
            let s = &mut q.slots[item.slot];
            s.acquired = true;
            s.cleanup = true;
            s.state = State::Acquired;
            s.fence = AndroidFence::default();
            if let Some(h) = q.history.iter_mut().find(|h| h.number == item.number) {
                h.state = 3;
            }
        }
        if !item.acquired_before {
            q.consumer_buffers[item.slot] = Some(item.buffer.clone());
        }
        q.consumer_numbers[item.slot] = item.number;
        item.buffer = q.consumer_buffers[item.slot].clone().ok_or(BAD)?;
        self.notify(&q, true);
        Ok(Some(item))
    }
    pub fn release_item(&self, item: &Item) -> i32 {
        let mut q = self.state.lock().unwrap();
        if q.consumer_buffers[item.slot]
            .as_ref()
            .is_none_or(|buffer| buffer.surface_handle() != item.buffer.surface_handle())
        {
            return 0;
        }
        let frame_number = q.consumer_numbers[item.slot];
        if q.slots[item.slot].number != frame_number {
            q.consumer_buffers[item.slot] = None;
            return 1;
        }
        if q.items.iter().any(|queued| queued.slot == item.slot) {
            return BAD;
        }
        let s = &mut q.slots[item.slot];
        if s.state == State::Acquired {
            s.state = State::Free;
            s.fence = AndroidFence::default();
        } else if s.cleanup {
            s.cleanup = false;
            q.consumer_buffers[item.slot] = None;
            return 1;
        } else {
            return BAD;
        }
        if let Some(buffer) = &s.buffer {
            self.release(buffer);
        } else {
            return BAD;
        }
        self.notify(&q, true);
        0
    }
    pub fn shutdown(&self) {
        let mut q = self.state.lock().unwrap();
        q.active = false;
        self.changed.notify_all();
    }
    pub fn owner(&self) -> u64 {
        self.owner
    }
}

#[cfg(test)]
mod service_edges_tests {
    use super::*;
    use jinnxd_kernel::{
        PreparationOptions, ProcessMemoryInput,
        service_host::{HostedOptions, HostedServer},
    };

    #[test]
    fn synchronous_queue_rejects_dequeue_when_slots_are_held() {
        let mut registry = crate::tests::registry(0x4000000).unwrap();
        let input =
            ProcessMemoryInput::hosted_service(b"queue", PreparationOptions::default()).unwrap();
        let process = registry.create_hosted(input).unwrap();
        process.start_hosted().unwrap();
        let server = HostedServer::new(
            &process,
            process.main_thread_id(),
            HostedOptions {
                storage: jinnxd_kernel::service_host::ServiceStorage::Hle { sm_server: false },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .unwrap();
        let nv = NvDriver::new(jinnxd_gpu::GpuRuntime::new().0, &server);
        let queue = BufferQueue::new(
            0,
            nv,
            Pacing::new(),
            Arc::new(|| (0, 1_000_000_000)),
            Arc::default(),
        );
        let mut state = queue.state.lock().unwrap();
        state.asynchronous = false;
        state.override_count = 1;
        state.has_queued = true;
        state.slots[0].state = State::Dequeued;
        // Stop avoids waiting if the minimum check incorrectly allows another dequeue.
        state.active = false;
        let (state, slot, status) = queue.free_slot(state, false);
        assert_eq!((slot, status), (-1, INVALID));
        assert!(state.slots[0].state == State::Dequeued);
    }
}
