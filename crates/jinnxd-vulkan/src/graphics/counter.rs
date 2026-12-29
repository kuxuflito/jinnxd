use crate::{Device, Error, Result};
use ash::vk;
use std::sync::Arc;

/// The counter reports supported by renderer callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CounterKind {
    SamplesPassed,
    PrimitivesGenerated,
    TransformFeedbackPrimitivesWritten,
    /// The byte position transform feedback reached in `buffer` since the
    /// buffer was bound. Unlike the other kinds it is a position, not an
    /// interval since the previous report.
    StreamingByteCount {
        buffer: u8,
    },
}
impl CounterKind {
    /// Number of report queues; every byte count shares one queue so reports
    /// of different buffers keep their order.
    pub const QUEUES: usize = POOLS;
    /// The report queue of this kind. It is also the index of the result pool
    /// whose slots hold the kind's results, so query plans index their
    /// per-queue and per-pool state with the one number.
    pub fn queue(self) -> usize {
        match self {
            Self::SamplesPassed => OCCLUSION_POOL,
            Self::PrimitivesGenerated => PRIMITIVES_POOL,
            Self::TransformFeedbackPrimitivesWritten => STREAM_POOL,
            Self::StreamingByteCount { .. } => FEEDBACK_COUNT_POOL,
        }
    }
}

/// One guest report result, in report order within the native recording.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CounterResult {
    pub kind: CounterKind,
    pub value: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CounterStatus {
    Unavailable(CounterResult),
    Ready(CounterResult),
}

#[derive(Clone, Copy)]
struct Slot {
    pool: usize,
    query: u32,
}
#[derive(Clone, Copy, Default)]
pub(super) struct CounterState {
    pub enabled: [bool; CounterKind::QUEUES],
    start_draw: [u64; CounterKind::QUEUES],
    clear: [bool; CounterKind::QUEUES],
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CounterOperation {
    Start,
    Report,
    Reset,
}
#[derive(Clone, Copy)]
struct QueryAction {
    end: Option<Slot>,
    begin: Option<Slot>,
    copy: bool,
    /// Copies a transform feedback byte position into a feedback count slot.
    feedback: Option<FeedbackCopy>,
}
#[derive(Clone, Copy)]
struct FeedbackCopy {
    source: vk::Buffer,
    offset: u64,
    slot: Slot,
}
const PAGE_QUERIES: u32 = 100;
/// Result pool of occlusion queries.
const OCCLUSION_POOL: usize = 0;
/// Result pool of primitives generated queries. Like the guest counter they
/// count the primitives the last vertex, tessellation or geometry stage emits.
const PRIMITIVES_POOL: usize = 1;
/// Result pool of transform feedback stream queries of stream 0, whose
/// primitives written count the primitives captures wrote to their buffers,
/// as the guest's streaming-primitives-succeeded counter does. Every capture
/// writes stream 0: translated shaders declare no other stream. A segment of
/// this pool begins at a capturing draw rather than with the rendering
/// instance, so rendering without captures records no stream query.
const STREAM_POOL: usize = 2;
/// Result pool of copied transform feedback byte positions. Its slots are
/// mapped result words without a query.
const FEEDBACK_COUNT_POOL: usize = 3;
/// The pools whose slots are queries, which a command buffer keeps active.
const QUERY_POOLS: usize = 3;
/// The query pools whose segments begin with each rendering instance.
const INSTANCE_POOLS: [usize; 2] = [OCCLUSION_POOL, PRIMITIVES_POOL];
/// The query pools that reset slots ahead when they need a fresh one, so that
/// a later report or reset of their counter inside rendering finds a reset
/// slot and records without ending rendering, which would also pause a
/// transform feedback capture.
const PREDICTED_POOLS: [usize; 2] = [OCCLUSION_POOL, STREAM_POOL];
const POOLS: usize = 4;
/// Bytes between the results of a pool's consecutive slots: a stream query
/// writes two values, the primitives written and then the primitives needed,
/// and the other slots one.
fn result_stride(pool: usize) -> u32 {
    if pool == STREAM_POOL { 16 } else { 8 }
}

/// One recording owner's native pages. Free slots remain independently reusable
/// while unrelated results from the same native page are still unread.
pub(crate) struct QueryAllocator {
    device: Arc<Device>,
    idle: [std::sync::Mutex<QuerySlots>; POOLS],
}
#[derive(Default)]
struct QuerySlots {
    pools: Vec<QueryPage>,
    prediction_storage: Vec<std::collections::VecDeque<QueryLocation>>,
    free: std::collections::VecDeque<QueryLocation>,
}

struct QueryPage {
    /// `None` for the feedback count pool.
    pool: Option<vk::QueryPool>,
    _results: crate::resources::Buffer,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
// Native result allocations are HOST_COHERENT, with a per-pool stride
// (`result_stride`) from the aligned Vulkan mapping base. Every CPU access to
// these words is AtomicU64; the allocator Arc retains the mapping after a slot
// is returned and reused.
struct QueryLocation {
    /// `None` for a feedback count slot.
    pool: Option<vk::QueryPool>,
    query: u32,
    /// Bytes between the results of the page's slots (`result_stride`).
    stride: u32,
    buffer: vk::Buffer,
    /// The slot's first result word, `query * stride` bytes into the page.
    mapped: QueryWord,
}
impl QueryLocation {
    /// The query pool of a slot in a query pool.
    fn query_pool(self) -> vk::QueryPool {
        self.pool.expect("a query slot belongs to a query pool")
    }
    /// The byte offset of the slot's results in `buffer`.
    fn offset(self) -> u64 {
        u64::from(self.query) * u64::from(self.stride)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct QueryWord(usize);
impl QueryWord {
    fn load(self) -> u64 {
        // SAFETY: QueryLocation's owner retains the eight-byte aligned Vulkan
        // mapping. All CPU accesses use this atomic type, including reuse;
        // external GPU writes follow the recorded transfer-to-host barrier.
        unsafe { std::sync::atomic::AtomicU64::from_ptr(self.0 as *mut u64) }
            .load(std::sync::atomic::Ordering::Relaxed)
    }
    fn store(self, value: u64) {
        // SAFETY: The same mapped-word invariant as load permits overlapping
        // CPU probes. Slot ownership separately orders GPU copies before reuse.
        unsafe { std::sync::atomic::AtomicU64::from_ptr(self.0 as *mut u64) }
            .store(value, std::sync::atomic::Ordering::Relaxed);
    }
}
unsafe fn record_query_copy(device: &Device, command: vk::CommandBuffer, location: QueryLocation) {
    let flags = vk::QueryResultFlags::WAIT
        | if device.capabilities().quirks.amd_windows {
            vk::QueryResultFlags::empty()
        } else {
            vk::QueryResultFlags::TYPE_64
        };
    unsafe {
        device.raw.cmd_copy_query_pool_results(
            command,
            location.query_pool(),
            location.query,
            1,
            location.buffer,
            location.offset(),
            u64::from(location.stride),
            flags,
        );
    }
}
/// Copies the 32-bit byte position into the low half of the result word and
/// clears the high half, which replaces the unavailable sentinel.
///
/// # Safety
///
/// `command` is recording outside rendering, after the capture that writes
/// the source counter ended, and the source counter and the result page stay
/// alive until the command buffer completes.
unsafe fn record_feedback_count_copy(
    device: &Device,
    command: vk::CommandBuffer,
    copy: FeedbackCopy,
    location: QueryLocation,
) {
    let result = location.offset();
    // SAFETY: The caller's contract covers the recording state and the
    // lifetimes; both ranges lie inside their buffers.
    unsafe {
        device.raw.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFORM_FEEDBACK_COUNTER_WRITE_EXT)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(copy.source)
                .offset(copy.offset)
                .size(4)],
            &[],
        );
        device.raw.cmd_copy_buffer(
            command,
            copy.source,
            location.buffer,
            &[vk::BufferCopy {
                src_offset: copy.offset,
                dst_offset: result,
                size: 4,
            }],
        );
        device
            .raw
            .cmd_fill_buffer(command, location.buffer, result + 4, 4, 0);
    }
}
unsafe fn query_copy_barrier(device: &Device, command: vk::CommandBuffer) {
    unsafe {
        device.raw.cmd_pipeline_barrier(
            command,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)],
            &[],
            &[],
        );
    }
}
#[derive(Default)]
struct QueryValue {
    exported: bool,
    next: Option<u32>,
    copied: bool,
    /// The query began, so it holds a result once it ends. A guest interval
    /// counts in one segment per rendering instance; segments that never
    /// began count nothing.
    begun: bool,
}
/// Copies an ended segment once, retaining its mapped availability across submissions.
///
/// # Safety
/// The query ended on this queue and its plan retains the native page. With
/// `rendering`, its deferred copy vector has room; otherwise the command is
/// recording outside rendering.
unsafe fn copy_query_result(
    device: &Device,
    command: vk::CommandBuffer,
    location: QueryLocation,
    value: &mut QueryValue,
    rendering: Option<&mut RenderingQueries>,
) -> bool {
    if !value.begun || value.copied {
        return false;
    }
    location
        .mapped
        .store(query_sentinel(device.capabilities().quirks.amd_windows));
    match rendering {
        Some(rendering) => rendering.copies.push(location),
        // SAFETY: The caller retains this ended query outside rendering.
        None => unsafe { record_query_copy(device, command, location) },
    }
    value.copied = true;
    true
}
/// The current segment of a guest counter interval: the slot that begins in
/// the next rendering instance, or that is open in the active one.
#[derive(Clone, Copy)]
struct ActiveQuery {
    current: u32,
}
/// Query slots reset ahead when a rendering instance needs a fresh segment
/// slot, so that the reports and instances after it find pre-reset slots and
/// record without ending rendering.
pub(super) const SEGMENT_PREDICTION: usize = 16;
/// The guest counter intervals that the rendering instances of a pass count.
pub(super) struct CountedRendering<'a> {
    pub(super) plan: &'a mut QueryPlan,
    pub(super) arena: &'a mut BatchQueries,
}
/// The queries open in the active rendering instance and the result copies
/// that wait for it to end.
///
/// Vulkan requires a query that begins inside a render pass instance to end in
/// the same instance, and result copies to record outside one. Queries
/// therefore begin with each rendering instance and end with it, and a guest
/// report inside rendering ends its query in place and defers the copy.
#[derive(Default)]
pub(super) struct RenderingQueries {
    open: [Option<QueryLocation>; QUERY_POOLS],
    copies: Vec<QueryLocation>,
}
impl RenderingQueries {
    /// Ends the active rendering instance on `command`: its queries end inside
    /// it, as VUID-vkCmdEndRendering-None-06999 requires, and the result
    /// copies deferred within it record after it.
    ///
    /// # Safety
    ///
    /// A rendering instance is active on `command`, and these are its queries.
    pub(super) unsafe fn end_rendering(&mut self, device: &Device, command: vk::CommandBuffer) {
        // SAFETY: Forwarded from this function's contract.
        unsafe {
            self.end(device, command);
            device.raw.cmd_end_rendering(command);
            self.copy(device, command)
        }
    }
    /// Forgets the queries and copies of a rendering instance whose command
    /// buffer is abandoned.
    pub(super) fn discard(&mut self) {
        self.open = [None; QUERY_POOLS];
        self.copies.clear();
    }
    /// Makes room for the result copies a report inside the active rendering
    /// instance defers.
    fn reserve_copies(&mut self, additional: usize) -> Result<()> {
        self.copies
            .try_reserve(additional)
            .map_err(|_| Error::Unsupported("deferred query copy metadata"))
    }
    /// Ends the open queries, inside the rendering instance that began them.
    unsafe fn end(&mut self, device: &Device, command: vk::CommandBuffer) {
        for location in self.open.iter_mut().filter_map(Option::take) {
            // SAFETY: The query began in this rendering instance on `command`.
            unsafe {
                device
                    .raw
                    .cmd_end_query(command, location.query_pool(), location.query);
            }
        }
    }
    /// Records the result copies of queries that ended, outside rendering.
    unsafe fn copy(&mut self, device: &Device, command: vk::CommandBuffer) {
        if self.copies.is_empty() {
            return;
        }
        for location in self.copies.drain(..) {
            // SAFETY: The query ended earlier on `command`, outside or in an
            // instance that ended, and its plan retains the mapped page.
            unsafe { record_query_copy(device, command, location) };
        }
        // SAFETY: The copies above precede their consumers' mapped reads.
        unsafe { query_copy_barrier(device, command) };
    }
}
fn query_sentinel(result32: bool) -> u64 {
    if result32 {
        0x0000_0000_ffff_fffe
    } else {
        0xffff_fffe_ffff_fffe
    }
}
/// The count a result word holds, or `None` while the sentinel half a copy
/// replaces is unwritten: the high half of a 64-bit count, the 32-bit count
/// itself. A 32-bit count is the word's low half; a stream query writes its
/// primitives needed into the high half.
fn query_result(value: u64, result32: bool) -> Option<u64> {
    if result32 {
        let count = value as u32;
        (count != SENTINEL_HALF).then_some(u64::from(count))
    } else {
        ((value >> 32) as u32 != SENTINEL_HALF).then_some(value)
    }
}
/// Each half of the 64-bit sentinel and the low half of the 32-bit one,
/// which a byte position never holds.
const SENTINEL_HALF: u32 = 0xffff_fffe;
/// A byte count result is the copied 32-bit position in the low half and a
/// filled zero in the high half, written by two transfers in either order.
/// Positions are multiples of four, so a half that still holds the sentinel
/// half means that half is not written yet.
fn feedback_count_available(value: u64) -> bool {
    value as u32 != SENTINEL_HALF && (value >> 32) as u32 != SENTINEL_HALF
}
impl QueryAllocator {
    pub(crate) fn new(device: Arc<Device>) -> Self {
        Self {
            device,
            idle: Default::default(),
        }
    }
    fn slots(&self, kind: usize) -> std::sync::MutexGuard<'_, QuerySlots> {
        self.idle[kind].lock().unwrap()
    }
    fn grow(&self, slots: &mut QuerySlots, kind: usize, needed: usize) -> Result<()> {
        while slots.free.len() < needed {
            slots
                .pools
                .try_reserve(1)
                .map_err(|_| Error::Message("query page metadata allocation failed".into()))?;
            // Reserve return capacity for leased slots too, so retirement never grows it.
            slots
                .free
                .try_reserve((slots.pools.len() + 1) * PAGE_QUERIES as usize - slots.free.len())
                .map_err(|_| Error::Message("query free slot allocation failed".into()))?;
            let stride = result_stride(kind);
            let results = crate::resources::Buffer::new(
                self.device.clone(),
                u64::from(PAGE_QUERIES) * u64::from(stride),
                vk::BufferUsageFlags::TRANSFER_DST,
            )?;
            let mapped = results
                .mapped_allocation_pointer()
                .ok_or(Error::Unsupported("query result mapping"))?
                as usize;
            let buffer = results.handle;
            let query_type = match kind {
                OCCLUSION_POOL => Some(vk::QueryType::OCCLUSION),
                PRIMITIVES_POOL => Some(vk::QueryType::PRIMITIVES_GENERATED_EXT),
                STREAM_POOL => Some(vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT),
                _ => None,
            };
            let handle = match query_type {
                // SAFETY: The retained device supports this pool's query kind;
                // QueryPage takes its unique handle and the mapped result owner.
                Some(query_type) => Some(unsafe {
                    self.device.raw.create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_count(PAGE_QUERIES)
                            .query_type(query_type),
                        None,
                    )?
                }),
                None => None,
            };
            slots.pools.push(QueryPage {
                pool: handle,
                _results: results,
            });
            slots.free.extend((0..PAGE_QUERIES).map(|query| {
                let mut location = QueryLocation {
                    pool: handle,
                    query,
                    stride,
                    buffer,
                    mapped: QueryWord(mapped),
                };
                location.mapped = QueryWord(mapped + location.offset() as usize);
                location.mapped.store(query_sentinel(
                    self.device.capabilities().quirks.amd_windows,
                ));
                location
            }));
        }
        Ok(())
    }
}
impl Drop for QueryAllocator {
    fn drop(&mut self) {
        for slots in &mut self.idle {
            for pool in slots
                .get_mut()
                .unwrap()
                .pools
                .drain(..)
                .filter_map(|page| page.pool)
            {
                // SAFETY: Native plans retain this allocator through their
                // fences, and cached views retain its mapping independently.
                // Final allocator ownership therefore has no in-flight use.
                unsafe {
                    self.device.raw.destroy_query_pool(pool, None);
                }
            }
        }
    }
}
pub(super) struct BatchQueries {
    owner: Arc<QueryAllocator>,
    future: [std::collections::VecDeque<QueryLocation>; POOLS],
}
impl BatchQueries {
    pub(super) fn new(queue: &crate::Queue) -> Self {
        Self {
            owner: queue.queries.clone(),
            future: Default::default(),
        }
    }
    /// Called only after successful submission on this allocator's Queue.
    /// Later resets of unused slots follow the submitted reset on the same queue.
    pub(super) fn submitted(&mut self) {
        for kind in 0..POOLS {
            if !self.future[kind].is_empty() {
                self.owner
                    .slots(kind)
                    .free
                    .extend(self.future[kind].drain(..));
            }
        }
    }
    fn reserve(
        &mut self,
        plan: &mut QueryPlan,
        counts: [u32; POOLS],
        prediction: &mut impl FnMut() -> usize,
    ) -> Result<()> {
        if counts == [0; POOLS] {
            return Ok(());
        }
        let mut predictions = [0; POOLS];
        let owner = &self.owner;
        let mut guards: [_; POOLS] = std::array::from_fn(|_| None);
        // Stage every fallible operation for BOTH kinds before transferring any
        // actual or predicted slot. Failed growth may leave extra free pages.
        let mut reset_capacity = 0;
        for kind in 0..POOLS {
            let count = counts[kind] as usize;
            if count == 0 {
                continue;
            }
            plan.buffers.locations[kind]
                .try_reserve(count)
                .map_err(|_| Error::Message("query slot allocation failed".into()))?;
            plan.buffers.values[kind]
                .try_reserve(count)
                .map_err(|_| Error::Message("query result allocation failed".into()))?;
            let mut slots = owner.slots(kind);
            if self.future[kind].capacity() == 0
                && let Some(storage) = slots.prediction_storage.pop()
            {
                self.future[kind] = storage;
            }
            self.owner.grow(
                &mut slots,
                kind,
                count.saturating_sub(self.future[kind].len()),
            )?;
            let fresh = count.saturating_sub(self.future[kind].len());
            let prediction = if PREDICTED_POOLS.contains(&kind) && fresh != 0 {
                prediction().min(slots.free.len().saturating_sub(fresh))
            } else {
                0
            };
            predictions[kind] = prediction;
            let required = self.future[kind].len().max(prediction);
            if self.future[kind].capacity() < required {
                let additional = required - self.future[kind].len();
                self.future[kind]
                    .try_reserve(additional)
                    .map_err(|_| Error::Message("query prediction allocation failed".into()))?;
            }
            reset_capacity += count + prediction;
            guards[kind] = Some(slots);
        }
        plan.buffers
            .resets
            .try_reserve(reset_capacity)
            .map_err(|_| Error::Message("query reset allocation failed".into()))?;
        for kind in 0..POOLS {
            if counts[kind] == 0 {
                continue;
            }
            for _ in 0..counts[kind] {
                let location = if let Some(location) = self.future[kind].pop_front() {
                    location
                } else {
                    let slots = guards[kind].as_mut().expect("fresh query slots reserved");
                    let location = slots.free.pop_front().unwrap();
                    plan.reset_slot(location.pool, location.query);
                    for _ in 0..predictions[kind] {
                        let Some(future) = slots.free.pop_front() else {
                            break;
                        };
                        plan.reset_slot(future.pool, future.query);
                        self.future[kind].push_back(future);
                    }
                    location
                };
                plan.buffers.locations[kind].push(location);
                plan.buffers.values[kind].push(QueryValue::default());
            }
        }
        Ok(())
    }
}
impl Drop for BatchQueries {
    fn drop(&mut self) {
        for kind in 0..POOLS {
            if self.future[kind].capacity() != 0 {
                let mut slots = self.owner.slots(kind);
                slots.free.extend(self.future[kind].drain(..));
                slots
                    .prediction_storage
                    .push(std::mem::take(&mut self.future[kind]));
            }
        }
    }
}
/// Immutable mapped read view whose cached completion survives slot retirement.
pub struct CounterRead {
    storage: std::sync::OnceLock<CounterStorage>,
    result: std::sync::OnceLock<CounterCompletion>,
    references: std::sync::atomic::AtomicUsize,
    host_reserved: std::sync::atomic::AtomicBool,
    creation: std::sync::atomic::AtomicU32,
}
#[derive(Clone, Copy)]
enum CounterCompletion {
    Ready(CounterResult),
    Discarded,
}
impl CounterCompletion {
    fn status(self) -> CounterStatus {
        match self {
            Self::Ready(result) => CounterStatus::Ready(result),
            Self::Discarded => unreachable!("discarded counter has no consuming reader"),
        }
    }
}
pub(crate) struct CounterStorage {
    owner: Arc<QueryAllocator>,
    kind: CounterKind,
    clear: bool,
    value: u64,
    locations: smallvec::SmallVec<[QueryLocation; 1]>,
}
const QUERY_REFERENCE: usize = 2;
const NATIVE_REFERENCE: usize = 1;
impl Default for CounterRead {
    fn default() -> Self {
        Self {
            storage: Default::default(),
            result: Default::default(),
            references: std::sync::atomic::AtomicUsize::new(0),
            host_reserved: std::sync::atomic::AtomicBool::new(false),
            creation: std::sync::atomic::AtomicU32::new(0),
        }
    }
}
const CREATION_LOCKED: u32 = 1;
const CREATION_CANCELLED: u32 = 2;
pub(crate) trait CounterCreationAction {
    type Output;
    fn run<const CANCELLED: bool>(self, read: &CounterRead) -> Self::Output;
}
struct CreationGuard<'a> {
    lock: &'a std::sync::atomic::AtomicU32,
    release: u32,
}
impl Drop for CreationGuard<'_> {
    fn drop(&mut self) {
        self.lock
            .store(self.release, std::sync::atomic::Ordering::Release);
    }
}
impl CounterRead {
    fn try_creation(&self, expected: u32) -> std::result::Result<CreationGuard<'_>, u32> {
        self.creation
            .compare_exchange(
                expected,
                expected | CREATION_LOCKED,
                std::sync::atomic::Ordering::Acquire,
                std::sync::atomic::Ordering::Relaxed,
            )
            .map(|_| CreationGuard {
                lock: &self.creation,
                release: expected,
            })
    }
    fn try_unlocked_creation(
        &self,
        mut observed: u32,
    ) -> std::result::Result<CreationGuard<'_>, u32> {
        while observed & CREATION_LOCKED == 0 {
            match self.try_creation(observed) {
                Ok(guard) => return Ok(guard),
                Err(actual) => observed = actual,
            }
        }
        Err(observed)
    }
    #[cold]
    fn lock_creation_slow(&self, observed: u32) -> CreationGuard<'_> {
        let mut observed = match self.try_unlocked_creation(observed) {
            Ok(guard) => return guard,
            Err(actual) => actual,
        };
        let mut spin = jinnxd_common::precise_sleep::SpinWait::default();
        loop {
            spin.spin_once();
            match self.try_unlocked_creation(observed & !CREATION_LOCKED) {
                Ok(guard) => return guard,
                Err(actual) => observed = actual,
            }
        }
    }
    fn lock_creation(&self) -> CreationGuard<'_> {
        match self.try_creation(0) {
            Ok(guard) => guard,
            Err(observed) => self.lock_creation_slow(observed),
        }
    }
    pub(crate) fn create<A: CounterCreationAction>(&self, action: A) -> A::Output {
        match self.try_creation(0) {
            Ok(_guard) => action.run::<false>(self),
            Err(observed) => {
                let mut guard = self.lock_creation_slow(observed);
                let cancelled = guard.release == CREATION_CANCELLED;
                guard.release = 0;
                if cancelled {
                    action.run::<true>(self)
                } else {
                    action.run::<false>(self)
                }
            }
        }
    }
    pub(crate) fn initialize_native(&self, copy: bool, available: impl FnOnce() -> bool) {
        use std::sync::atomic::Ordering;
        self.references
            .store(QUERY_REFERENCE + usize::from(copy), Ordering::Relaxed);
        if self.host_reserved.load(Ordering::Relaxed) {
            let reserved = !available();
            if reserved {
                self.references
                    .fetch_add(QUERY_REFERENCE, Ordering::Relaxed);
            }
            self.host_reserved.store(reserved, Ordering::Relaxed);
        }
    }
    pub(crate) fn release_created_consumer(&self) {
        self.release_query_reference();
    }
    /// Releases the queue's query reference after its callback and disposal.
    pub(crate) fn release_consumer(&self) {
        if matches!(self.result.get(), Some(CounterCompletion::Ready(_))) {
            self.release_query_reference();
            return;
        }
        let mut creation = self.lock_creation();
        self.retire();
        if self.storage.get().is_some() {
            self.release_query_reference();
        } else {
            creation.release |= CREATION_CANCELLED;
        }
    }
    /// Both threaded admission and backend Begin use the same reservation fact.
    pub fn reserve_host<E>(
        &self,
        available: impl FnOnce() -> std::result::Result<bool, E>,
    ) -> std::result::Result<bool, E> {
        if self.storage.get().is_none() {
            let _creation = self.lock_creation();
            if self.storage.get().is_none() {
                self.host_reserved
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                return Ok(true);
            }
        }
        self.reserve_native(available)
    }
    pub(crate) fn reserve_native<E>(
        &self,
        available: impl FnOnce() -> std::result::Result<bool, E>,
    ) -> std::result::Result<bool, E> {
        use std::sync::atomic::Ordering;
        if self.host_reserved.load(Ordering::Relaxed) {
            return Ok(true);
        }
        if available()? {
            return Ok(false);
        }
        // The first unavailable grant normally has only consumer + native
        // ownership. Failed CAS supplies the actual state without an initial
        // count load; a closed query can never be resurrected by another actor.
        let mut expected = QUERY_REFERENCE + NATIVE_REFERENCE;
        let mut desired = expected + QUERY_REFERENCE;
        loop {
            match self.references.compare_exchange(
                expected,
                desired,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.host_reserved.store(true, Ordering::Relaxed);
                    return Ok(true);
                }
                Err(actual) => {
                    if actual < QUERY_REFERENCE {
                        return Ok(false);
                    }
                    expected = actual;
                    desired = actual
                        .checked_add(QUERY_REFERENCE)
                        .expect("counter query reference overflow");
                }
            }
        }
    }
    pub(crate) fn host_eligible(&self) -> bool {
        let storage = self
            .storage
            .get()
            .expect("conditional before native counter creation");
        storage.kind == CounterKind::SamplesPassed && storage.clear
    }
    pub(crate) fn release_host(&self) {
        self.host_reserved
            .store(false, std::sync::atomic::Ordering::Relaxed);
        self.release_query_reference();
    }
    fn release_query_reference(&self) {
        use std::sync::atomic::Ordering;
        let previous = self.references.fetch_sub(QUERY_REFERENCE, Ordering::AcqRel);
        if previous == QUERY_REFERENCE
            || previous == QUERY_REFERENCE + NATIVE_REFERENCE && self.is_ready()
        {
            self.return_slots();
        }
    }
    pub(crate) fn complete_native(&self) {
        use std::sync::atomic::Ordering;
        let previous = self
            .references
            .fetch_sub(NATIVE_REFERENCE, Ordering::AcqRel);
        if previous == NATIVE_REFERENCE && !self.is_ready() {
            self.return_slots();
        }
    }
    pub fn is_published(&self) -> bool {
        self.storage.get().is_some()
    }
    pub(crate) fn discard(&self) {
        self.result.get_or_init(|| CounterCompletion::Discarded);
    }
    pub(crate) fn publish(&self, storage: CounterStorage) {
        assert!(self.storage.set(storage).is_ok(), "counter published twice");
    }
    fn is_ready(&self) -> bool {
        matches!(self.result.get(), Some(CounterCompletion::Ready(_)))
    }
    fn retire(&self) {
        self.result.get_or_init(|| CounterCompletion::Discarded);
    }
    fn return_slots(&self) {
        if let Some(storage) = self.storage.get() {
            storage.return_slots();
        }
    }
    pub(crate) fn available_for_host(&self) -> std::result::Result<bool, ()> {
        if let Some(result) = self.result.get() {
            return match result {
                CounterCompletion::Ready(_) => Ok(true),
                CounterCompletion::Discarded => Err(()),
            };
        }
        let Some(storage) = self.storage.get() else {
            return Ok(false);
        };
        let sentinel = query_sentinel(storage.owner.device.capabilities().quirks.amd_windows);
        // Host reservation rejects only the complete sentinel; consumer waits
        // also test its high word.
        Ok(storage
            .locations
            .iter()
            .all(|location| location.mapped.load() != sentinel))
    }
    pub(crate) fn bind_consumer(&self) -> std::result::Result<Option<CounterReader<'_>>, ()> {
        if matches!(self.result.get(), Some(CounterCompletion::Discarded)) {
            return Err(());
        }
        Ok(self.storage.get().map(|storage| CounterReader {
            read: self,
            storage,
            result32: storage.owner.device.capabilities().quirks.amd_windows,
        }))
    }
}
pub(crate) struct CounterReader<'a> {
    read: &'a CounterRead,
    storage: &'a CounterStorage,
    result32: bool,
}
impl CounterReader<'_> {
    pub(crate) fn poll(&mut self) -> CounterStatus {
        let count = |result| match self.storage.kind {
            CounterKind::StreamingByteCount { .. } => {
                feedback_count_available(result).then_some(result)
            }
            _ => query_result(result, self.result32),
        };
        let mut value = self.storage.value;
        for location in &self.storage.locations {
            let result = location.mapped.load();
            let Some(count) = count(result) else {
                return CounterStatus::Unavailable(CounterResult {
                    kind: self.storage.kind,
                    value: value.wrapping_add(result),
                });
            };
            value = value.wrapping_add(count);
        }
        let result = CounterResult {
            kind: self.storage.kind,
            value,
        };
        self.read
            .result
            .get_or_init(|| CounterCompletion::Ready(result))
            .status()
    }
}
impl CounterStorage {
    fn return_slots(&self) {
        if !self.locations.is_empty() {
            self.owner
                .slots(self.kind.queue())
                .free
                .extend(self.locations.iter().copied());
        }
    }
}

struct Report {
    kind: CounterKind,
    clear: bool,
    copy: bool,
    value: u64,
    slot: Option<Slot>,
    retention: Option<crate::gal::NativeCounterRetention>,
    /// The transform feedback counter a byte count copies, retained until
    /// the plan's submission completes.
    _feedback: Option<super::BufferRange>,
}
#[derive(Default)]
pub(crate) struct QueryBuffers {
    resets: Vec<(vk::QueryPool, u32, u32)>,
    locations: [Vec<QueryLocation>; POOLS],
    values: [Vec<QueryValue>; POOLS],
    commands: Vec<Option<QueryAction>>,
    reports: Vec<Report>,
}
impl std::fmt::Debug for QueryBuffers {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryBuffers")
            .field("locations", &self.locations.each_ref().map(Vec::len))
            .field("reports", &self.reports.len())
            .finish_non_exhaustive()
    }
}
pub(super) struct QueryPlan {
    owner: Arc<QueryAllocator>,
    buffers: QueryBuffers,
    reuse: Option<Box<QueryBuffers>>,
    active_queries: [Option<ActiveQuery>; QUERY_POOLS],
    state: CounterState,
    roots: [Option<Slot>; CounterKind::QUEUES],
    accumulated: [u64; QUERY_POOLS],
}
impl std::ops::Deref for QueryPlan {
    type Target = QueryBuffers;
    fn deref(&self) -> &Self::Target {
        &self.buffers
    }
}
impl std::ops::DerefMut for QueryPlan {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.buffers
    }
}
impl QueryPlan {
    pub(super) fn empty(owner: Arc<QueryAllocator>, mut reuse: Option<Box<QueryBuffers>>) -> Self {
        let buffers = match &mut reuse {
            Some(storage) => std::mem::take(storage.as_mut()),
            None => QueryBuffers::default(),
        };
        Self {
            owner,
            buffers,
            reuse,
            active_queries: [None; QUERY_POOLS],
            state: CounterState::default(),
            roots: [None; CounterKind::QUEUES],
            accumulated: [0; QUERY_POOLS],
        }
    }
    pub(super) fn take_buffers(&mut self) -> Option<Box<QueryBuffers>> {
        let used = self.buffers.commands.capacity() != 0
            || self
                .buffers
                .locations
                .iter()
                .any(|locations| locations.capacity() != 0);
        self.return_unexported();
        self.buffers.reports.clear();
        for values in &mut self.buffers.values {
            values.clear();
        }
        self.buffers.resets.clear();
        self.buffers.commands.clear();
        if !used {
            return None;
        }
        let buffers = std::mem::take(&mut self.buffers);
        let storage = match self.reuse.take() {
            Some(mut storage) => {
                *storage = buffers;
                storage
            }
            None => Box::new(buffers),
        };
        Some(storage)
    }
    fn return_unexported(&mut self) {
        for kind in 0..POOLS {
            if !self.buffers.locations[kind].is_empty() {
                self.owner.slots(kind).free.extend(
                    self.buffers.locations[kind]
                        .drain(..)
                        .zip(&self.buffers.values[kind])
                        .filter_map(|(location, value)| (!value.exported).then_some(location)),
                );
            }
        }
    }

    /// Feedback count slots have no query to reset.
    fn reset_slot(&mut self, pool: Option<vk::QueryPool>, query: u32) {
        let Some(pool) = pool else {
            return;
        };
        if let Some((previous, first, count)) = self.buffers.resets.last_mut()
            && *previous == pool
            && *first + *count == query
        {
            *count += 1;
            return;
        }
        self.buffers.resets.push((pool, query, 1));
    }

    pub(super) fn append(
        &mut self,
        arena: &mut BatchQueries,
        commands: impl IntoIterator<
            Item = (CounterKind, CounterOperation, u64),
            IntoIter: ExactSizeIterator,
        >,
        mut prediction: impl FnMut() -> usize,
    ) -> Result<()> {
        let commands = commands.into_iter();
        self.buffers.commands.clear();
        self.buffers.commands.resize(commands.len(), None);
        let mut counts = [0u32; POOLS];
        let base = self
            .locations
            .each_ref()
            .map(|locations| locations.len() as u32);
        let capabilities = arena.owner.device.capabilities();
        let supported = |kind: usize| match kind {
            OCCLUSION_POOL => true,
            PRIMITIVES_POOL => capabilities.primitives_generated_queries,
            // Without stream queries the counter reports zero, captures
            // included. A device without native transform feedback has none:
            // its captures write storage buffers, which no query counts and
            // which keep no byte position to derive the count from.
            STREAM_POOL => capabilities.transform_feedback_queries,
            _ => false,
        };
        let next = |counts: &mut [u32; POOLS], kind: usize| -> Result<Option<Slot>> {
            if !supported(kind) {
                return Ok(None);
            }
            let query = base[kind]
                .checked_add(counts[kind])
                .ok_or(Error::Unsupported("counter query count"))?;
            counts[kind] += 1;
            Ok(Some(Slot { pool: kind, query }))
        };
        for (index, (kind, operation, draw)) in commands.enumerate() {
            let k = kind.queue();
            if operation == CounterOperation::Start
                && self.state.enabled[k]
                && self.roots[k].is_none()
            {
                self.roots[k] = next(&mut counts, k)?;
                if let Some(slot) = self.roots[k] {
                    self.active_queries[k] = Some(ActiveQuery {
                        current: slot.query,
                    });
                }
            }
            self.counter_operation(index, kind, operation, draw, || next(&mut counts, k))?;
        }
        arena.reserve(self, counts, &mut prediction)?;
        Ok(())
    }
    fn counter_operation(
        &mut self,
        index: usize,
        kind: CounterKind,
        operation: CounterOperation,
        draw_index: u64,
        mut next: impl FnMut() -> Result<Option<Slot>>,
    ) -> Result<()> {
        let k = kind.queue();
        if operation == CounterOperation::Start {
            if self.state.enabled[k] {
                if let Some(root) = self.roots[k]
                    && self.active_queries[root.pool].is_some()
                    && !self.current_begun(root.pool)
                {
                    self.buffers.commands[index] = Some(QueryAction {
                        end: None,
                        begin: Some(root),
                        copy: false,
                        feedback: None,
                    });
                }
                return Ok(());
            }
            self.state.enabled[k] = true;
            let root = next()?;
            self.roots[k] = root;
            self.buffers.commands[index] = Some(QueryAction {
                end: None,
                begin: root,
                copy: false,
                feedback: None,
            });
        } else {
            if !self.state.enabled[k] {
                // A counter that starts on first use has counted nothing yet.
                // A reset starts its first interval; a report reads zero, and
                // its caller then starts the next interval.
                if operation == CounterOperation::Reset {
                    self.state.clear[k] = true;
                    self.state.start_draw[k] = draw_index;
                    return self.counter_operation(index, kind, CounterOperation::Start, 0, next);
                }
                self.state.start_draw[k] = draw_index;
                self.buffers.reports.push(Report {
                    kind,
                    clear: false,
                    copy: false,
                    value: 0,
                    slot: None,
                    retention: None,
                    _feedback: None,
                });
                return Ok(());
            }
            if operation == CounterOperation::Reset {
                self.state.clear[k] = true;
                if let Some(accumulated) = self.accumulated.get_mut(k) {
                    *accumulated = 0;
                }
            }
            // Reset leaves an untouched current query open.
            let drawn = draw_index.wrapping_sub(self.state.start_draw[k]) != 0
                || (k < QUERY_POOLS && self.current_begun(k));
            if operation == CounterOperation::Reset && !drawn {
                return Ok(());
            }
            let previous = self.roots[k];
            let report = operation == CounterOperation::Report;
            let copy = report && drawn && previous.is_some();
            if report {
                self.state.start_draw[k] = draw_index;
                self.buffers.reports.push(Report {
                    kind,
                    clear: std::mem::take(&mut self.state.clear[k]),
                    copy,
                    value: self.accumulated.get_mut(k).map_or(0, std::mem::take),
                    slot: previous.filter(|_| copy),
                    retention: None,
                    _feedback: None,
                });
            }
            let reset = operation == CounterOperation::Reset;
            let root = if reset { next()? } else { None };
            self.buffers.commands[index] = Some(QueryAction {
                end: previous,
                begin: root,
                copy,
                feedback: None,
            });
            self.roots[k] = root;
        }
        Ok(())
    }
    /// Plans a report of a transform feedback byte position. `counter` is the
    /// four-byte word the latest capture into the buffer ended with; without
    /// one nothing was captured since the buffer was bound, and the report
    /// completes as zero.
    pub(super) fn report_feedback_count(
        &mut self,
        arena: &mut BatchQueries,
        kind: CounterKind,
        counter: Option<super::BufferRange>,
        mut prediction: impl FnMut() -> usize,
    ) -> Result<()> {
        self.buffers.commands.clear();
        self.buffers.commands.resize(1, None);
        self.buffers
            .reports
            .try_reserve(1)
            .map_err(|_| Error::Unsupported("counter report metadata"))?;
        let slot = if counter.is_some() {
            let query = u32::try_from(self.buffers.locations[FEEDBACK_COUNT_POOL].len())
                .map_err(|_| Error::Unsupported("counter query count"))?;
            let mut counts = [0; POOLS];
            counts[FEEDBACK_COUNT_POOL] = 1;
            arena.reserve(self, counts, &mut prediction)?;
            Some(Slot {
                pool: FEEDBACK_COUNT_POOL,
                query,
            })
        } else {
            None
        };
        if let (Some(slot), Some(counter)) = (slot, &counter) {
            self.buffers.commands[0] = Some(QueryAction {
                end: None,
                begin: None,
                copy: true,
                feedback: Some(FeedbackCopy {
                    source: counter.buffer.inner.handle,
                    offset: counter.offset,
                    slot,
                }),
            });
        }
        self.buffers.reports.push(Report {
            kind,
            clear: false,
            copy: slot.is_some(),
            value: 0,
            slot,
            retention: None,
            _feedback: counter,
        });
        Ok(())
    }
    pub(super) fn needs_reset(&self) -> bool {
        !self.buffers.resets.is_empty()
    }
    pub(super) unsafe fn reset(&mut self, command: vk::CommandBuffer) {
        for (pool, first, count) in self.buffers.resets.drain(..) {
            unsafe {
                self.owner
                    .device
                    .raw
                    .cmd_reset_query_pool(command, pool, first, count);
            }
        }
    }
    /// Whether the current segment of `kind` began. A slot planned in this
    /// append but not yet reserved has not.
    fn current_begun(&self, kind: usize) -> bool {
        self.active_queries[kind].is_some_and(|active| {
            self.buffers.values[kind]
                .get(active.current as usize)
                .is_some_and(|value| value.begun)
        })
    }
    /// Whether a guest counter interval is active.
    pub(super) fn has_active(&self) -> bool {
        self.active_queries.iter().any(Option::is_some)
    }
    pub(super) fn has_boundary(&self, index: usize) -> bool {
        self.buffers
            .commands
            .get(index)
            .copied()
            .flatten()
            .is_some_and(|action| {
                action.end.is_some() || action.begin.is_some() || action.feedback.is_some()
            })
    }
    /// Whether the boundary of command `index` can record inside rendering:
    /// it resets no query and copies no feedback counter, and no reset is
    /// pending, so the reset of every slot this plan holds, the one it begins
    /// included, recorded earlier on this queue.
    pub(super) fn boundary_fits_rendering(&self, index: usize) -> bool {
        !self.needs_reset()
            && self
                .buffers
                .commands
                .get(index)
                .copied()
                .flatten()
                .is_none_or(|action| action.feedback.is_none())
    }
    /// Reserves the result copies that the boundary of command `index`
    /// defers inside `rendering`: one per begun segment of the interval it
    /// ends.
    pub(super) fn reserve_rendering_copies(
        &self,
        index: usize,
        rendering: &mut RenderingQueries,
    ) -> Result<()> {
        let Some(QueryAction {
            end: Some(slot),
            copy: true,
            ..
        }) = self.buffers.commands.get(index).copied().flatten()
        else {
            return Ok(());
        };
        let values = &self.buffers.values[slot.pool];
        let mut begun = 0;
        let mut query = Some(slot.query);
        while let Some(index) = query {
            let value = &values[index as usize];
            begun += usize::from(value.begun && !value.copied);
            query = value.next;
        }
        rendering.reserve_copies(begun)
    }
    /// Records the native actions of command `index` on this plan's device
    /// and lease; unsupported counters have no native commands. Pages and
    /// slots remain retained through submission completion or unsubmitted
    /// abort.
    ///
    /// With `rendering`, the boundary records inside that active rendering
    /// instance (see `boundary_fits_rendering`), after
    /// `reserve_rendering_copies`: the ended query's copies wait for the
    /// instance to end, and a begun counter starts at once. Without
    /// it the boundary records outside rendering, where no query is open, and
    /// a begun counter starts with the next rendering instance. A begun
    /// transform feedback counter starts at the next capturing draw either way.
    ///
    /// # Safety
    ///
    /// `command` records this plan's lease, and `rendering` holds the queries
    /// of the rendering instance active on it, if any.
    pub(super) unsafe fn boundary(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        index: usize,
        mut rendering: Option<&mut RenderingQueries>,
    ) {
        let Some(action) = self.buffers.commands.get(index).copied().flatten() else {
            return;
        };
        let sentinel = query_sentinel(device.capabilities().quirks.amd_windows);
        if let Some(copy) = action.feedback {
            debug_assert!(
                rendering.is_none(),
                "feedback copies record outside rendering"
            );
            let location = self.buffers.locations[copy.slot.pool][copy.slot.query as usize];
            location.mapped.store(sentinel);
            // SAFETY: The boundary is outside rendering, after transform
            // feedback ended; this plan retains the counter and the mapped page.
            unsafe {
                record_feedback_count_copy(device, command, copy, location);
                query_copy_barrier(device, command);
            }
        }
        if let Some(slot) = action.end
            && let Some(active) = self.active_queries[slot.pool].take()
        {
            let current = self.buffers.locations[slot.pool][active.current as usize];
            if let Some(rendering) = rendering.as_deref_mut()
                && rendering.open[slot.pool] == Some(current)
            {
                rendering.open[slot.pool] = None;
                // SAFETY: The query began in the active rendering instance.
                unsafe {
                    device
                        .raw
                        .cmd_end_query(command, current.query_pool(), current.query);
                }
            }
            let mut copied = false;
            let mut query = slot.query as usize;
            loop {
                let location = self.buffers.locations[slot.pool][query];
                let value = &mut self.buffers.values[slot.pool][query];
                // A segment that never began counted nothing.
                if action.copy && value.begun {
                    // SAFETY: The segment ended on this queue; this plan owns
                    // its page and reserve_rendering_copies reserved any deferral.
                    copied |= unsafe {
                        copy_query_result(
                            device,
                            command,
                            location,
                            value,
                            rendering.as_deref_mut(),
                        )
                    };
                } else if !value.begun {
                    location.mapped.store(0);
                }
                match value.next {
                    Some(next) => query = next as usize,
                    None => break,
                }
            }
            if copied && rendering.is_none() {
                // SAFETY: The transfers above precede their consumers'
                // coherent mapped observation.
                unsafe {
                    query_copy_barrier(device, command);
                }
            }
        }
        if let Some(slot) = action.begin {
            match self.active_queries[slot.pool] {
                Some(active) => debug_assert_eq!(active.current, slot.query),
                None => {
                    self.active_queries[slot.pool] = Some(ActiveQuery {
                        current: slot.query,
                    });
                }
            }
            if let Some(rendering) = rendering
                && INSTANCE_POOLS.contains(&slot.pool)
            {
                // SAFETY: No reset is pending (`boundary_fits_rendering`), so
                // the slot's reset recorded earlier on this queue, and the
                // rendering instance is active.
                unsafe { self.begin_segment(device, command, slot.pool, rendering) };
            }
        }
    }
    /// Begins the current segment of `kind` inside the active rendering
    /// instance unless it began already.
    ///
    /// # Safety
    ///
    /// `command` records this plan's lease inside the rendering instance of
    /// `rendering`, and no reset is pending, so the current slot's reset
    /// recorded earlier on this queue.
    unsafe fn begin_segment(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        kind: usize,
        rendering: &mut RenderingQueries,
    ) {
        let Some(active) = self.active_queries[kind] else {
            return;
        };
        let value = &mut self.buffers.values[kind][active.current as usize];
        if value.begun {
            return;
        }
        value.begun = true;
        let location = self.buffers.locations[kind][active.current as usize];
        let flags = if kind == OCCLUSION_POOL && device.features().occlusion_query_precise != 0 {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        };
        // SAFETY: Forwarded from this function's contract; one query per pool
        // is active.
        unsafe {
            device
                .raw
                .cmd_begin_query(command, location.query_pool(), location.query, flags);
        }
        rendering.open[kind] = Some(location);
    }
    /// Prepares the segments the next rendering instance begins: an interval
    /// whose current segment began already continues in a new chained slot.
    /// Records the pending resets.
    ///
    /// # Safety
    ///
    /// `command` records this plan's lease outside rendering.
    pub(super) unsafe fn prepare_segments(
        &mut self,
        arena: &mut BatchQueries,
        command: vk::CommandBuffer,
    ) -> Result<()> {
        let mut counts = [0; POOLS];
        for (kind, count) in counts.iter_mut().take(QUERY_POOLS).enumerate() {
            *count = u32::from(self.current_begun(kind));
        }
        if counts != [0; POOLS] {
            let mut next = [0; QUERY_POOLS];
            for (kind, next) in next.iter_mut().enumerate() {
                *next = u32::try_from(self.buffers.locations[kind].len())
                    .map_err(|_| Error::Unsupported("query segment index overflow"))?;
            }
            arena.reserve(self, counts, &mut || SEGMENT_PREDICTION)?;
            for (kind, &count) in counts.iter().take(QUERY_POOLS).enumerate() {
                if count != 0 {
                    let next = next[kind];
                    let active = self.active_queries[kind].as_mut().unwrap();
                    self.buffers.values[kind][active.current as usize].next = Some(next);
                    active.current = next;
                }
            }
        }
        if self.needs_reset() {
            // SAFETY: Forwarded from this function's contract.
            unsafe { self.reset(command) };
        }
        Ok(())
    }
    /// Begins the current segments of the instance pools inside a rendering
    /// instance that just began, after `prepare_segments`.
    ///
    /// # Safety
    ///
    /// `command` records this plan's lease inside the rendering instance of
    /// `rendering`, which began after `prepare_segments` recorded the pending
    /// resets, so the reset of every current slot recorded earlier on this
    /// queue.
    pub(super) unsafe fn begin_segments(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        rendering: &mut RenderingQueries,
    ) {
        for kind in INSTANCE_POOLS {
            // SAFETY: Forwarded from this function's contract.
            unsafe { self.begin_segment(device, command, kind, rendering) };
        }
    }
    /// Begins the current transform feedback segment before a capturing draw
    /// unless it began already. A segment that began in an earlier rendering
    /// instance was followed by a fresh slot when this instance began
    /// (`prepare_segments`).
    ///
    /// # Safety
    ///
    /// `command` records this plan's lease inside the rendering instance of
    /// `rendering`, which began after `prepare_segments`. No reset is pending:
    /// every reservation records its resets before the next draw, so the
    /// current slot's reset recorded earlier on this queue.
    pub(super) unsafe fn begin_capture_segment(
        &mut self,
        device: &Device,
        command: vk::CommandBuffer,
        rendering: &mut RenderingQueries,
    ) {
        debug_assert!(
            !self.needs_reset(),
            "a capturing draw with a pending query reset"
        );
        // SAFETY: Forwarded from this function's contract.
        unsafe { self.begin_segment(device, command, STREAM_POOL, rendering) };
    }
    /// Copies ended unreported segments so later continuations can fold ready
    /// prefixes without retaining query slots for the whole guest interval.
    ///
    /// # Safety
    /// The command records outside rendering after its queries ended; this
    /// plan retains every referenced native page through submission completion.
    pub(super) unsafe fn finish(&mut self, command: vk::CommandBuffer) {
        let mut copied = false;
        for kind in 0..QUERY_POOLS {
            let mut query = self.roots[kind].map(|slot| slot.query);
            while let Some(index) = query {
                let location = self.buffers.locations[kind][index as usize];
                let value = &mut self.buffers.values[kind][index as usize];
                // SAFETY: Every segment ended before close, and this plan owns
                // the pages until completion or a same-queue continuation.
                copied |= unsafe {
                    copy_query_result(&self.owner.device, command, location, value, None)
                };
                query = value.next;
            }
        }
        if copied {
            // SAFETY: The copies above precede the mapped prefix reads.
            unsafe { query_copy_barrier(&self.owner.device, command) };
        }
    }
    /// Transfers unreported intervals, folding copied ready prefixes into
    /// their sums. The preceding submission retains folded slots until its
    /// fence; transferred slots have one return owner in this plan.
    pub(super) fn continue_from(&mut self, previous: &mut Self) -> Result<()> {
        let mut roots = [None; QUERY_POOLS];
        let mut sums = previous.accumulated;
        let result32 = self.owner.device.capabilities().quirks.amd_windows;
        for kind in 0..QUERY_POOLS {
            let Some(active) = previous.active_queries[kind] else {
                continue;
            };
            let mut root = previous.roots[kind]
                .expect("active query interval root")
                .query;
            while root != active.current {
                let value = &previous.buffers.values[kind][root as usize];
                let result = previous.buffers.locations[kind][root as usize]
                    .mapped
                    .load();
                let Some(count) = query_result(result, result32).filter(|_| value.copied) else {
                    break;
                };
                sums[kind] = sums[kind].wrapping_add(count);
                root = value.next.expect("query segment precedes current");
            }
            roots[kind] = Some(root);
            let mut count = 0;
            let mut query = Some(root);
            while let Some(index) = query {
                count += 1;
                query = previous.buffers.values[kind][index as usize].next;
            }
            let total = self.buffers.locations[kind]
                .len()
                .checked_add(count)
                .ok_or(Error::Unsupported("continued query count"))?;
            u32::try_from(total).map_err(|_| Error::Unsupported("continued query count"))?;
            self.buffers.locations[kind]
                .try_reserve(count)
                .map_err(|_| Error::Unsupported("continued query metadata"))?;
            self.buffers.values[kind]
                .try_reserve(count)
                .map_err(|_| Error::Unsupported("continued query metadata"))?;
        }
        self.state = previous.state;
        self.accumulated = sums;
        for (kind, root) in roots.into_iter().enumerate() {
            let Some(root) = root else { continue };
            let first = self.buffers.locations[kind].len() as u32;
            let mut query = Some(root);
            while let Some(index) = query {
                let location = previous.buffers.locations[kind][index as usize];
                let value = &mut previous.buffers.values[kind][index as usize];
                let next = value.next;
                value.exported = true;
                let destination = self.buffers.locations[kind].len() as u32;
                self.buffers.locations[kind].push(location);
                self.buffers.values[kind].push(QueryValue {
                    exported: false,
                    next: next.map(|_| destination + 1),
                    copied: value.copied,
                    begun: value.begun,
                });
                query = next;
            }
            self.roots[kind] = Some(Slot {
                pool: kind,
                query: first,
            });
            self.active_queries[kind] = Some(ActiveQuery {
                current: self.buffers.locations[kind].len() as u32 - 1,
            });
            previous.active_queries[kind] = None;
            previous.roots[kind] = None;
            previous.accumulated[kind] = 0;
        }
        Ok(())
    }
    pub(super) fn initialize_counter(&self, read: &CounterRead) -> bool {
        let report = self.buffers.reports.last().unwrap();
        read.initialize_native(report.copy, || {
            let Some(slot) = report.slot else {
                return false;
            };
            let sentinel = query_sentinel(self.owner.device.capabilities().quirks.amd_windows);
            let mut query = slot.query as usize;
            loop {
                if self.buffers.locations[slot.pool][query].mapped.load() == sentinel {
                    return false;
                }
                match self.buffers.values[slot.pool][query].next {
                    Some(next) => query = next as usize,
                    None => return true,
                }
            }
        });
        report.copy
    }
    pub(super) fn prepare_counter_storage(&self) -> Result<CounterStorage> {
        let report_index = self
            .reports
            .len()
            .checked_sub(1)
            .ok_or(Error::Unsupported("counter report index"))?;
        let report = self
            .reports
            .get(report_index)
            .ok_or(Error::Unsupported("counter report index"))?;
        let mut locations = smallvec::SmallVec::new();
        if let Some(slot) = report.slot {
            let mut index = slot.query as usize;
            loop {
                locations
                    .try_reserve(1)
                    .map_err(|_| Error::Unsupported("counter read allocation"))?;
                locations.push(self.buffers.locations[slot.pool][index]);
                match self.buffers.values[slot.pool][index].next {
                    Some(next) => index = next as usize,
                    None => break,
                }
            }
        }
        Ok(CounterStorage {
            owner: self.owner.clone(),
            kind: report.kind,
            clear: report.clear,
            value: report.value,
            locations,
        })
    }
    pub(super) fn publish_counter_storage(&mut self, read: &CounterRead, storage: CounterStorage) {
        let report = self.buffers.reports.last().unwrap();
        if let Some(slot) = report.slot {
            let mut index = slot.query as usize;
            loop {
                self.buffers.values[slot.pool][index].exported = true;
                match self.buffers.values[slot.pool][index].next {
                    Some(next) => index = next as usize,
                    None => break,
                }
            }
        }
        read.publish(storage);
    }
    pub(super) fn retain_counter(&mut self, owner: crate::gal::NativeCounterReport) {
        let report = self.buffers.reports.last_mut().unwrap();
        if report.copy {
            report.retention = Some(crate::gal::NativeCounterRetention(owner));
        }
    }
}

impl Drop for QueryPlan {
    fn drop(&mut self) {
        self.return_unexported();
    }
}

#[cfg(test)]
mod tests {
    impl crate::gal::CounterView for CounterRead {
        fn counter_read(&self) -> &CounterRead {
            self
        }
    }
    use super::*;
    fn empty_plan(queue: &crate::Queue) -> QueryPlan {
        QueryPlan::empty(queue.queries.clone(), None)
    }
    #[cfg(feature = "fault-injection")]
    struct NativePublication<'a>(&'a mut QueryPlan);
    #[cfg(feature = "fault-injection")]
    impl CounterCreationAction for NativePublication<'_> {
        type Output = ();
        fn run<const CANCELLED: bool>(self, read: &CounterRead) {
            self.0.initialize_counter(read);
            let storage = self.0.prepare_counter_storage().unwrap();
            self.0.publish_counter_storage(read, storage);
            if CANCELLED {
                read.release_created_consumer();
            }
        }
    }
    #[cfg(feature = "fault-injection")]
    fn publish_counter(plan: &mut QueryPlan, owner: crate::gal::NativeCounterReport) {
        owner.read().create(NativePublication(plan));
        plan.retain_counter(owner);
    }

    #[test]
    fn query_sentinel_keeps_amd_upper_word_and_partial_write_policy() {
        assert_eq!(query_sentinel(true) >> 32, 0);
        assert_eq!(query_result(query_sentinel(true), true), None);
        assert_eq!(query_result(0x0000_0000_ffff_fffd, true), Some(0xffff_fffd));
        assert_eq!(query_result(0xffff_fffe_0000_0001, false), None);
        assert_eq!(query_result(1, false), Some(1));
    }
    #[test]
    #[ignore = "requires Vulkan shader objects and Khronos validation"]
    #[cfg(feature = "fault-injection")]
    fn mapped_query_precedes_fence_and_survives_slot_reuse() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        let mut arena = BatchQueries::new(&queue);
        let mut plan = empty_plan(&queue);
        arena.reserve(&mut plan, [0, 1, 0, 0], &mut || 1).unwrap();
        let slot = Slot { pool: 1, query: 0 };
        plan.commands.push(Some(QueryAction {
            end: None,
            begin: Some(slot),
            copy: false,
            feedback: None,
        }));
        plan.commands.push(Some(QueryAction {
            end: Some(slot),
            begin: None,
            copy: true,
            feedback: None,
        }));
        plan.reports.push(Report {
            kind: CounterKind::PrimitivesGenerated,
            clear: false,
            copy: true,
            value: 0,
            slot: Some(slot),
            retention: None,
            _feedback: None,
        });
        let (event, consumer) = crate::gal::CounterEvent::new(CounterRead::default());
        let read = consumer.view().clone();
        publish_counter(&mut plan, event.into_native());
        let mut reader = consumer.bind_consumer().unwrap().unwrap();
        let location = plan.buffers.locations[1][0];
        assert_eq!(
            reader.poll(),
            CounterStatus::Unavailable(CounterResult {
                kind: CounterKind::PrimitivesGenerated,
                value: query_sentinel(device.capabilities().quirks.amd_windows),
            })
        );
        assert_eq!(read.available_for_host(), Ok(false));
        assert!(read.reserve_host(|| Ok::<_, ()>(false)).unwrap());
        if !device.capabilities().quirks.amd_windows {
            // No GPU command has been submitted. Exercise the distinct host-probe
            // and consumer-wait predicates on mapped data.
            location.mapped.store(0xffff_fffe_0000_0007);
            assert_eq!(read.available_for_host(), Ok(true));
            assert!(matches!(reader.poll(), CounterStatus::Unavailable(_)));
            location.mapped.store(query_sentinel(false));
        }
        assert!(
            !queue.queries.idle[1]
                .lock()
                .unwrap()
                .free
                .contains(&location)
        );
        let commands = crate::resources::Commands::new(&queue, 1).unwrap();
        let command = commands.buffers[0];
        let fence = Arc::new(
            crate::resources::Fence::pooled(&queue, crate::resources::FencePurpose::Render)
                .unwrap(),
        );
        let mut kind =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let gate = unsafe {
            device
                .raw
                .create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut kind),
                    None,
                )
                .unwrap()
        };
        unsafe {
            device
                .raw
                .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            plan.reset(command);
            plan.boundary(&device, command, 0, None);
            let mut rendering = RenderingQueries::default();
            plan.prepare_segments(&mut arena, command).unwrap();
            device.raw.cmd_begin_rendering(
                command,
                &vk::RenderingInfo::default()
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D::default(),
                        extent: vk::Extent2D {
                            width: 1,
                            height: 1,
                        },
                    })
                    .layer_count(1),
            );
            plan.begin_segments(&device, command, &mut rendering);
            rendering.end_rendering(&device, command);
            plan.boundary(&device, command, 1, None);
            assert!(
                !queue.queries.idle[1]
                    .lock()
                    .unwrap()
                    .free
                    .contains(&location)
            );
            assert!(matches!(reader.poll(), CounterStatus::Unavailable(_)));
            device.raw.end_command_buffer(command).unwrap();
            let queue_handle = queue.lock();
            device
                .raw
                .queue_submit(
                    *queue_handle,
                    &[vk::SubmitInfo::default().command_buffers(&[command])],
                    vk::Fence::null(),
                )
                .unwrap();
            // The terminal fence owns both this query buffer and its blocked
            // tail. Separate native calls keep the driver from hoisting waits
            // across the first query copy while preserving one lifetime owner.
            let values = [1];
            let mut timeline =
                vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
            device
                .raw
                .queue_submit(
                    *queue_handle,
                    &[vk::SubmitInfo::default()
                        .wait_semaphores(&[gate])
                        .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])
                        .push_next(&mut timeline)],
                    fence.handle,
                )
                .unwrap();
        }
        commands.submitted(fence.clone());
        arena.submitted();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let observed = loop {
            if let CounterStatus::Ready(result) = reader.poll() {
                break Some(result);
            }
            if std::time::Instant::now() >= deadline {
                break None;
            }
            std::thread::yield_now();
        };
        let fence_ready = fence.ready().unwrap();
        drop(consumer);
        let held_for_host = !queue.queries.idle[1]
            .lock()
            .unwrap()
            .free
            .contains(&location);
        read.release_host();
        let returned_before_fence = queue.queries.idle[1]
            .lock()
            .unwrap()
            .free
            .contains(&location);
        // Always release the real GPU gate before assertions/owner teardown.
        unsafe {
            device
                .raw
                .signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gate).value(1))
                .unwrap();
        }
        fence.wait().unwrap();
        unsafe {
            device.raw.destroy_semaphore(gate, None);
        }
        assert_eq!(observed.unwrap().value, 0);
        assert!(!fence_ready);
        assert!(held_for_host);
        assert!(returned_before_fence);
        let mut reused = empty_plan(&queue);
        arena
            .reserve(&mut reused, [0, 100, 0, 0], &mut || 1)
            .unwrap();
        assert!(reused.locations[1].contains(&location));
        assert_eq!(read.available_for_host(), Ok(true));
        // A cached read view does not own an unread slot lease. Native
        // publication/consumer owners, rather than cache eviction, retire it.
        let mut abandoned = empty_plan(&queue);
        arena
            .reserve(&mut abandoned, [0, 1, 0, 0], &mut || 1)
            .unwrap();
        abandoned.reports.push(Report {
            kind: CounterKind::PrimitivesGenerated,
            clear: false,
            copy: true,
            value: 0,
            slot: Some(Slot { pool: 1, query: 0 }),
            retention: None,
            _feedback: None,
        });
        let (unread, consumer) = crate::gal::CounterEvent::new(CounterRead::default());
        let cached = consumer.view().clone();
        // Cancellation precedes native creation, while its queued owner stays
        // live. Creation must apply the deferred release before slot retirement.
        drop(consumer);
        publish_counter(&mut abandoned, unread.into_native());
        let unread_location = abandoned.locations[1][0];
        assert!(
            !queue.queries.idle[1]
                .lock()
                .unwrap()
                .free
                .contains(&unread_location)
        );
        // This plan was never submitted; dropping it safely abandons its copy.
        drop(abandoned);
        assert!(
            queue.queries.idle[1]
                .lock()
                .unwrap()
                .free
                .contains(&unread_location)
        );
        assert!(cached.available_for_host().is_err());
        drop((
            cached, reused, plan, read, arena, commands, fence, queue, device,
        ));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
    #[test]
    #[ignore = "requires Vulkan shader objects and Khronos validation"]
    fn query_pages_share_slots_until_result_owners_release() {
        let instance = crate::Instance::new(&[], true).unwrap();
        let log = instance.validation_log();
        let (device, queue) = Device::headless(&instance).unwrap();
        // Sixteen sparse batches retain sixteen slots, not sixteen native pages.
        let mut plans = Vec::new();
        for _ in 0..16 {
            let mut arena = BatchQueries::new(&queue);
            let mut plan = empty_plan(&queue);
            arena.reserve(&mut plan, [1, 0, 0, 0], &mut || 32).unwrap();
            assert_eq!(
                plan.buffers.resets.iter().map(|range| range.2).sum::<u32>(),
                33
            );
            let commands = crate::resources::Commands::new(&queue, 1).unwrap();
            let command = commands.buffers[0];
            let fence = Arc::new(
                crate::resources::Fence::pooled(&queue, crate::resources::FencePurpose::Render)
                    .unwrap(),
            );
            unsafe {
                device
                    .raw
                    .begin_command_buffer(command, &vk::CommandBufferBeginInfo::default())
                    .unwrap();
                plan.reset(command);
                device.raw.end_command_buffer(command).unwrap();
                device
                    .raw
                    .queue_submit(
                        *queue.lock(),
                        &[vk::SubmitInfo::default().command_buffers(&[command])],
                        fence.handle,
                    )
                    .unwrap();
            }
            commands.submitted(fence.clone());
            arena.submitted();
            assert!(arena.future[0].is_empty());
            fence.wait().unwrap();
            drop((commands, arena));
            plans.push(plan);
        }
        let handle = plans[0].locations[0][0].pool;
        assert!(
            plans
                .iter()
                .all(|plan| plan.buffers.locations[0][0].pool == handle)
        );
        assert_eq!(queue.queries.idle[0].lock().unwrap().pools.len(), 1);
        let retained = plans.remove(0);
        drop(plans);
        // An unread slot does not pin its 99 neighbours, even across large waves.
        for _ in 0..3 {
            let mut arena = BatchQueries::new(&queue);
            let mut large = empty_plan(&queue);
            arena
                .reserve(&mut large, [201, 0, 0, 0], &mut || 16)
                .unwrap();
            assert!(!large.locations[0].contains(&retained.locations[0][0]));
            assert_eq!(queue.queries.idle[0].lock().unwrap().pools.len(), 3);
            drop((large, arena));
        }
        assert_eq!(queue.queries.idle[0].lock().unwrap().free.len(), 299);
        drop(retained);
        assert_eq!(queue.queries.idle[0].lock().unwrap().free.len(), 300);
        let mut arena = BatchQueries::new(&queue);
        let mut first = empty_plan(&queue);
        arena.reserve(&mut first, [1, 0, 0, 0], &mut || 32).unwrap();
        let mut second = empty_plan(&queue);
        arena
            .reserve(&mut second, [1, 0, 0, 0], &mut || 16)
            .unwrap();
        assert!(!second.needs_reset());
        drop((first, second, arena));
        let other = queue.target().background().unwrap();
        let held = queue.queries.idle[0].lock().unwrap();
        let mut independent = empty_plan(&other);
        let mut other_arena = BatchQueries::new(&other);
        other_arena
            .reserve(&mut independent, [1, 0, 0, 0], &mut || 1)
            .unwrap();
        assert_ne!(independent.locations[0][0].pool, handle);
        drop(held);
        drop((independent, other_arena, other, queue, device));
        assert!(log.messages().is_empty(), "{:?}", log.messages());
    }
}
