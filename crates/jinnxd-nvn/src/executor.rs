//! The executor: it runs on the GPU back (`jinnxd_gpu::HostDriverExecutor`) and turns the
//! submitted recordings into renderer commands. Ready queues may pass parked queues; each
//! queue retains its submission order.
use super::{
    commands::{self, ExecChunk, ExecutionPlan, MAX_CALL_DEPTH, RecordingSnapshots, Unreached},
    descriptor_tables::{DescriptorChange, DescriptorSnapshot},
    draw::{DrawState, QueueDrawState},
    entries::Shared,
    event::{Acquire, CpuSignals, Release as EventRelease, Storage as EventStorage},
    groups::targets::{BoundTargets, Targets},
    image_table::{NewImage, Rebacking},
    images::{Access, Refresh},
    pools::{self, NewPool, ReleasedWord},
    record::{Command, Execute, Header, Run},
    rectangles::{Origin, Rectangles},
    release::console::TimestampClock,
    sync,
    timeline::{Dependency, Retired, Timeline},
    unsupported::unsupported,
    virtual_pools::AddressMapping,
};
use jinnxd_common::host_time::HostInstant;
use jinnxd_gpu::{
    FAST_GPU_TIME_DIVISOR, GpuTime, HostDriverContext, HostDriverError, HostDriverExecutor,
    StagedWriteBack, TextureInfo,
};
use jinnxd_kernel::RetainedProcessMemory;
use jinnxd_vulkan::{
    driver::Parts,
    gal::{OwnedBuffer, TextureView},
    graphics::DepthMode,
};
use std::{
    collections::VecDeque,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

mod address_store_gate;
mod dispatch;
mod published_waits;
mod submissions;
pub(crate) mod transport;
mod work_claims;
pub(crate) use address_store_gate::AddressStoreGate;
use dispatch::Op;
pub(crate) use dispatch::{DrawCommand, StateCommand};
pub(crate) use submissions::Submissions;
use submissions::{MAX_QUEUES, WORK_CAPACITY};
use transport::Transport;
pub(crate) use work_claims::WorkClaim;

/// One item of submitted work. A parked queue retains its position relative to its later work.
pub(crate) enum Work {
    Commands {
        queue: u32,
        steps: Steps,
    },
    AddQueue(u32),
    /// The devices' depth mode and window origin from here on.
    DeviceModes(DeviceModes),
    /// A texture's new host image, before any work that uses it.
    AddImage(NewImage),
    /// The image of a texture the game made again, before any work that uses the new texture.
    PlaceImageAgain(u32),
    /// Remaps virtual addresses and images before later submissions. Earlier parked work
    /// may see the change too.
    Reback {
        images: Vec<Rebacking>,
        mappings: Vec<AddressMapping>,
        finalized_virtual: Option<u64>,
    },
    /// The GPU reservation of a virtual memory pool.
    AddVirtualPool(std::ops::Range<u64>),
    /// The game got an address in the virtual pool at this one, before any work whose programs
    /// use it.
    AddressVirtualPool(u64),
    /// A memory pool the GPU can access, before any work that uses it.
    AddPool(NewPool),
    /// A finalized memory pool and the host images over its storage, after the work that used
    /// them.
    ReleasePool {
        id: u32,
        images: Vec<u32>,
    },
    /// A finalized pool's buffers, id and image ids, retained through renderer completion.
    RetirePool {
        id: u32,
        buffers: Vec<OwnedBuffer>,
        images: Vec<u32>,
        completion: u64,
    },
    /// A texture or sampler pool's change, in order with the submissions.
    Descriptors(DescriptorChange),
    /// A new program content's bytes, before any submission whose programs have it.
    ProgramContent {
        id: u32,
        bytes: Arc<[u8]>,
    },
    /// Drops the FSR history of a finalized `NVNdlssNetwork`, by its network instance.
    DropDlssNetwork(u32),
}
/// One single-step queue operation outside a command-buffer batch.
pub(crate) enum InlineStep {
    /// The queue position a display frame waits for, the storage it presents and the fence
    /// value the presentation's completion reaches; none in unbounded pacing or once the
    /// timeline has failed.
    Present {
        token: u64,
        address: u64,
        fence: Option<(u64, Dependency)>,
    },
    /// The game's flush: the work before it starts on the GPU.
    Flush,
    Fence {
        value: u64,
        dependency: Dependency,
    },
    Wait(Wait),
}

/// A dependency that parks its queue until the producer signals it.
pub(crate) enum Wait {
    Event(Acquire),
    /// An imported sync retains its cancellable guest syncpoint registrations.
    GuestSync(Box<sync::ImportedAcquire>),
    HostSync(Dependency),
}

/// A release and the index of its completion fence in the batch's `fences`.
#[derive(Clone, Copy)]
pub(crate) struct ReleaseStep {
    pub(crate) release: EventRelease,
    pub(crate) location: u64,
    pub(crate) fence: u32,
}

/// `NVNdepthMode` and `NVNwindowOriginMode` of the devices.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeviceModes {
    pub(crate) depth: u32,
    pub(crate) origin: u32,
}

/// Submission storage retained by its queue between uses.
pub(crate) struct Batch {
    /// The batch's execution chunks and the recordings and flat buffers they name, each held
    /// once.
    plan: ExecutionPlan,
    /// Index of the next chunk to execute in `plan.chunks`.
    next_chunk: usize,
    fences: Vec<(u64, Dependency)>,
    releases: Vec<ReleaseStep>,
    waits: Vec<Wait>,
    /// The arrays of the deferred binds, copied at submission.
    deferred: Vec<u8>,
    pools: pools::PoolRanges,
    /// The pool over each page as the batch saw it at its first look.
    pool_pages: Option<Arc<pools::Pages>>,
    /// The registrations replaced while this batch was pending behind a queue wait.
    descriptors: Option<Box<DescriptorSnapshot>>,
    /// Whether execution has started, even if the batch is parked at a wait.
    started: bool,
}
const BATCHES_PER_QUEUE: usize = 8;
/// How long an epoch with recorded work stays open, while the GPU is busy, before a flush or
/// the end of the executor's work hands it over.
const RECORDED_EPOCH_WINDOW: std::time::Duration = std::time::Duration::from_millis(1);
/// How long an epoch with fences waiting for their completion stays open, while the GPU is
/// busy and no one waits on them, before a fence or the end of the executor's work completes
/// it.
const FENCED_EPOCH_WINDOW: std::time::Duration = std::time::Duration::from_millis(1);
/// The entry whose batches run their steps, named in their errors.
pub(crate) const SUBMIT_ENTRY: &str = "nvnQueueSubmitCommands";
/// The entry that enqueues a present, named in its errors.
const PRESENT_ENTRY: &str = "nvnQueuePresentTexture";
/// The execution chunks a new batch has room for: a game's loading submits one command buffer
/// that reaches 9172 command spans and commands decoded at submission, a chunk each. A batch
/// grows past it and keeps its largest size when it is recycled, unless its submission failed.
const BATCH_CAPACITY: usize = 16384;
/// The most execution chunks or recordings they name that one submission reaches. `MAX_CALL_DEPTH`
/// stops cycles, and calling a recording copies its spans into control memory the game provides,
/// but a content that calls one command place twice at each of those levels reaches exponentially
/// many recordings; this stops such a walk at a few hundred MiB of chunks and reached recordings,
/// 256 times the starting capacity, instead of exhausting memory.
const MAX_BATCH_CHUNKS: usize = 1 << 22;
impl Batch {
    fn new() -> Self {
        Self {
            plan: ExecutionPlan::with_capacity(BATCH_CAPACITY),
            next_chunk: 0,
            fences: Vec::with_capacity(BATCH_CAPACITY),
            releases: Vec::new(),
            waits: Vec::new(),
            deferred: Vec::new(),
            pools: pools::PoolRanges::default(),
            pool_pages: None,
            descriptors: None,
            started: false,
        }
    }
    fn skip_noops(&mut self) {
        while self.next_chunk < self.plan.chunks.len()
            && matches!(self.plan.chunks[self.next_chunk], ExecChunk::Skip)
        {
            self.next_chunk += 1;
        }
    }
    fn is_empty(&self) -> bool {
        self.next_chunk >= self.plan.chunks.len()
    }
    /// Empties the batch of a failed submission and gives back what it grew to beyond
    /// `BATCH_CAPACITY`.
    #[cold]
    fn clear_to_start(&mut self) {
        self.plan.clear_to(BATCH_CAPACITY);
        self.next_chunk = 0;
        self.fences.clear();
        self.fences.shrink_to(BATCH_CAPACITY);
        self.releases.clear();
        self.releases.shrink_to_fit();
        self.waits.clear();
        self.waits.shrink_to_fit();
        self.deferred.clear();
        self.deferred.shrink_to_fit();
    }
}

/// What a queue runs for one submission: a command-buffer batch's execution chunks, or one
/// queue operation.
pub(crate) enum Steps {
    Recording(Box<Batch>),
    /// One step outside a batch, with the pools the game had initialized when it was enqueued
    /// for a step whose image refresh looks them up.
    Inline {
        step: Option<InlineStep>,
        pools: Option<pools::PoolRanges>,
    },
}
impl Steps {
    fn is_empty(&self) -> bool {
        match self {
            Self::Recording(batch) => batch.is_empty(),
            Self::Inline { step, .. } => step.is_none(),
        }
    }
    fn exchange_pools(&mut self, pools: &mut pools::HostPools) {
        match self {
            Self::Recording(batch) => pools.exchange_ranges(
                &mut batch.pools,
                batch
                    .pool_pages
                    .as_mut()
                    .expect("a scheduled batch captures its pool pages"),
            ),
            // The executor's own pool over each page serves the step: it runs after every
            // batch enqueued before it.
            Self::Inline {
                pools: Some(ranges),
                ..
            } => pools.exchange_pool_ranges(ranges),
            Self::Inline { pools: None, .. } => {}
        }
    }
}

struct QueueState {
    draws: Box<QueueDrawState>,
    rectangles: Rectangles,
    targets: Targets,
    shading_rate: super::groups::shading_rate::ShadingRate,
    copy_strides: super::groups::transfers::CopyStrides,
    blocked: bool,
    /// The event wait the queue is parked on.
    parked_event: Option<ParkedEvent>,
    present: u64,
    /// The epoch that ends with the queue's last present, which the submit thread hands to
    /// the queue before the renderer presents.
    present_epoch: u64,
}
impl QueueState {
    fn new() -> Self {
        Self {
            draws: Box::default(),
            rectangles: Rectangles::default(),
            targets: Targets::default(),
            shading_rate: Default::default(),
            copy_strides: Default::default(),
            blocked: false,
            parked_event: None,
            present: 0,
            present_epoch: 0,
        }
    }
}
/// An event release's word, which reaches the pool's chunk when its completion retires.
#[derive(Clone, Copy)]
struct EventWord {
    address: u64,
    released: ReleasedWord,
    completion: u64,
}

#[derive(Clone, Copy)]
struct EventValue {
    word: u32,
    from_memory: bool,
}

/// An event wait a queue is parked on, and the value of the first executor release to the
/// event word since it parked that satisfies it; CPU signals record theirs in `PublishedWaits`. The
/// queue's GPU would see that value while it waits, so the wait is met even when a later write
/// replaces it before the queue runs again.
#[derive(Clone, Copy)]
struct ParkedEvent {
    acquire: Acquire,
    met: Option<EventValue>,
}

/// The event words that the executor's GPU releases wrote, by pool id. The executor evaluates
/// acquires on the CPU, so it uses earlier releases in command order until their writes reach
/// pool storage, and keeps each word until it reads the word after the release completed. A
/// game keeps few events per pool.
#[derive(Default)]
struct EventWords(Vec<Vec<EventWord>>);
impl EventWords {
    /// The last release's word at `storage` that the executor has not read since it completed.
    fn get(&self, storage: EventStorage) -> Option<EventWord> {
        self.0
            .get(storage.pool as usize)?
            .iter()
            .find(|word| word.address == storage.address)
            .copied()
    }
    /// Records a release's `word` in pool `pool`, in place of the earlier release's there.
    fn insert(&mut self, pool: u32, word: EventWord) {
        let index = pool as usize;
        if self.0.len() <= index {
            self.0.resize_with(index + 1, Vec::new);
        }
        let words = &mut self.0[index];
        words.retain(|kept| kept.address != word.address);
        words.push(word);
    }
    /// Forgets the release's word at `storage`.
    fn remove(&mut self, storage: EventStorage) {
        if let Some(words) = self.0.get_mut(storage.pool as usize) {
            words.retain(|kept| kept.address != storage.address);
        }
    }
    /// Forgets the words of released pool `pool`, whose id and storage another pool may take.
    fn release(&mut self, pool: u32) {
        if let Some(words) = self.0.get_mut(pool as usize) {
            words.clear();
        }
    }
}

/// Report counts captured when a completion is issued, retired once that completion finishes.
#[derive(Clone, Copy)]
struct ReportCompletion {
    sequence: u64,
    reports: u64,
    counter_reports: u64,
}

/// The executor's state, which the command groups' executions run against. The executor core
/// owns the queue work, fences and device modes; the fields the groups use are theirs to read
/// and change through their owners' methods.
pub(crate) struct Executor {
    runs: Arc<[Option<Run>]>,
    /// How the executor runs an ordinary command of each entry.
    ops: Box<[Op]>,
    started: bool,
    /// Set once the game is stopping.
    stopping: Arc<AtomicBool>,
    submissions: Arc<Submissions>,
    timeline: Arc<Timeline>,
    work: VecDeque<Work>,
    recordings: Arc<RecordingSnapshots>,
    /// The thread that prepares the reaches of command places and control dispatchers that
    /// submissions reach again; none when it could not start, and submissions walk every reach.
    reach_preparer: Option<std::thread::JoinHandle<()>>,
    queues: Vec<QueueState>,
    active_queue: Option<u32>,
    completion_issued: u64,
    /// Recorder epoch covered by `completion_issued`, so pool releases skip redundant empty
    /// completions when no GPU work was recorded or handed over since.
    completion_epoch: u64,
    /// The completions issued when the last present ran.
    presented_completions: u64,
    /// The run-end completion issued for address work without its own fence.
    address_completion: u64,
    /// Whether ordinary commands ran after the last renderer fence.
    engine_commands: bool,
    engine_fence: Option<Dependency>,
    completion_retired: Arc<Retired>,
    modes: DeviceModes,
    pub(crate) memory: RetainedProcessMemory,
    /// The driver's timestamp epoch, which counter reports count from: the recorder
    /// calibrates the GPU clock against it.
    epoch: Instant,
    report_ticks_per_second: u64,
    /// The reports issued so far, numbered from zero in command order.
    reports: u64,
    /// When the current open epoch first recorded commands, for coalescing tiny submissions.
    epoch_opened_at: Option<HostInstant>,
    /// Coalesced fence values awaiting the next completion hand-over.
    pending_fences: smallvec::SmallVec<[u64; 8]>,
    /// Whether any coalesced fence came from a GPU `SignalEvent` release that guest CPU code may
    /// observe in memory without calling `nvnSyncWait`.
    pending_event_release: bool,
    /// The completion sequence and report counts of each completion after which reports ran,
    /// oldest first, until it retires.
    report_completions: VecDeque<ReportCompletion>,
    /// Counter reports before this number have been retired in the recorder.
    retired_counter_reports: u64,
    /// The event words the executor's releases wrote.
    event_words: EventWords,
    /// Sends each completion to the thread that waits for the GPU.
    completions: Option<Arc<Completions>>,
    /// The driver's timeline, from the executor's start.
    parts: Option<Arc<Parts>>,
    address_store_gate: Arc<AddressStoreGate>,
    pub(crate) draws: DrawState,
    pub(crate) rectangles: Rectangles,
    /// The bound render targets, which a texture clear binds its texture in place of.
    pub(crate) targets: Targets,
    pub(crate) shading_rate: super::groups::shading_rate::ShadingRate,
    /// Whether the recorder holds a queue with a non-full-rate palette.
    recorder_has_rates: bool,
    /// The render targets the renderer holds.
    pub(crate) bound_targets: BoundTargets,
    pub(crate) copy_strides: super::groups::transfers::CopyStrides,
}
impl Executor {
    pub(crate) fn new(
        shared: Shared,
        graphics_constant_buffer_size: Option<usize>,
        host: &crate::Host<'_>,
    ) -> Self {
        let Shared {
            timeline,
            submissions,
            memory,
            epoch,
            runs,
            uniform_pages,
            family,
            unsaved_surfaces,
            finalized_pools,
            open_saves,
            recordings,
            created_programs,
        } = shared;
        let completion_retired = Arc::new(Retired::default());
        let address_store_gate = Arc::new(AddressStoreGate::default());
        let draws = DrawState::new(
            memory.clone(),
            uniform_pages,
            family,
            unsaved_surfaces,
            finalized_pools,
            open_saves,
            created_programs,
            address_store_gate.clone(),
            graphics_constant_buffer_size,
            host.forced_anisotropy,
            host.program_replacements.clone(),
            host.replacement_outcomes.clone(),
            host.task_stage,
            host.large_level_conversion,
        );
        Self {
            started: false,
            stopping: host.gpu.host_driver_stopping(),
            ops: runs.iter().map(|run| Op::new(run, outside_span)).collect(),
            runs,
            submissions,
            timeline,
            work: VecDeque::with_capacity(WORK_CAPACITY),
            reach_preparer: spawn_reach_preparer(&recordings),
            recordings,
            queues: Vec::new(),
            active_queue: None,
            completion_issued: 0,
            completion_epoch: 0,
            presented_completions: 0,
            address_completion: 0,
            engine_commands: false,
            engine_fence: None,
            completion_retired,
            address_store_gate,
            modes: DeviceModes {
                depth: DEPTH_MODE_NEAR_IS_MINUS_W,
                origin: WINDOW_ORIGIN_LOWER_LEFT,
            },
            draws,
            memory,
            epoch,
            report_ticks_per_second: report_ticks_per_second(family.timestamp, host.gpu_time),
            reports: 0,
            epoch_opened_at: None,
            pending_fences: smallvec::SmallVec::new(),
            pending_event_release: false,
            report_completions: VecDeque::new(),
            retired_counter_reports: 0,
            event_words: EventWords::default(),
            completions: None,
            parts: None,
            rectangles: Rectangles::default(),
            targets: Targets::default(),
            shading_rate: Default::default(),
            recorder_has_rates: false,
            bound_targets: BoundTargets::default(),
            copy_strides: Default::default(),
        }
    }
    /// The completion whose sync point follows the commands sent so far.
    pub(crate) fn next_completion(&self) -> u64 {
        self.completion_issued + 1
    }
    /// The number of the next report.
    pub(crate) fn next_report(&mut self) -> u64 {
        self.reports += 1;
        self.reports - 1
    }
    /// Forgets the state kept until a completion retires for the completions retired so far.
    /// Kept update bytes retire with the last update on their page, so until then they lie over
    /// memory the CPU may have written since an earlier update's completion retired.
    fn retire_completions(&mut self) -> Result<(), HostDriverError> {
        let retired = self.completion_retired.get();
        self.draws.pools.retire_uniform_writes(retired);
        self.retire_reports(retired);
        self.draws.operand_writes.retired(retired);
        self.draws.retire_address_writes(retired)?;
        self.address_store_gate.mark_retired(retired);
        Ok(())
    }
    /// Tells the render conditions and recorder which reports completed by retired completion
    /// `retired`: pool memory holds their bytes.
    fn retire_reports(&mut self, retired: u64) {
        let mut last = None;
        while let Some(&entry) = self.report_completions.front()
            && entry.sequence <= retired
        {
            last = Some(entry);
            self.report_completions.pop_front();
        }
        if let Some(entry) = last {
            self.draws.reports.complete(entry.reports);
            self.draws.pools.reports_completed(entry.reports);
            if entry.counter_reports > self.retired_counter_reports {
                self.retired_counter_reports = entry.counter_reports;
                self.draws
                    .recorder()
                    .retire_counter_reports(entry.counter_reports);
            }
        }
    }
    /// Retires completions when the completion thread is gated on retiring address-table stores.
    #[inline]
    fn retire_address_stores_if_needed(&mut self) -> Result<(), HostDriverError> {
        if self
            .address_store_gate
            .needs_wait(self.completion_retired.get())
        {
            self.retire_completions()?;
        }
        Ok(())
    }
    /// Ends an evaluated render condition whose operands the command wrote, and sends the
    /// binds the command deferred.
    #[inline(always)]
    fn finish_gated(&mut self) -> Result<(), HostDriverError> {
        self.draws.finish_render_condition()?;
        if self.draws.pools.has_deferred_binds() {
            self.draws.send_deferred_binds()?;
        }
        Ok(())
    }
    /// Runs the command records packed into `words` and `data_slice`. Finished recordings
    /// hold no records compaction dropped, so every record here runs.
    fn execute_slice(
        &mut self,
        words: &[u64],
        data_slice: &[u8],
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        if words.is_empty() {
            return Ok(());
        }
        self.engine_commands = true;
        let mut position = 0usize;
        let mut data = 0usize;
        while position < words.len() {
            let header = Header(words[position]);
            debug_assert!(!header.dropped());
            let (end, data_end) = (position + header.words(), data + header.data());
            let command = Command::record(&words[position..end]);
            let bytes = &data_slice[data..data_end];
            self.run_op(
                self.ops[usize::from(header.entry())],
                command,
                bytes,
                context,
            )?;
            (position, data) = (end, data_end);
        }
        Ok(())
    }
    /// Runs a command that ends an evaluated render condition before it runs, and sends the
    /// binds it deferred.
    fn run_ending(
        &mut self,
        execute: Execute,
        command: &Command,
        bytes: &[u8],
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        if self.draws.has_render_condition() {
            self.draws.end_render_condition()?;
        }
        execute(self, command, bytes, context)?;
        if self.draws.pools.has_deferred_binds() {
            self.draws.send_deferred_binds()?;
        }
        Ok(())
    }
    fn switch_queue(&mut self, queue: u32) -> Result<(), HostDriverError> {
        if self.active_queue == Some(queue) {
            return Ok(());
        }
        if let Some(active) = self.active_queue {
            self.exchange_state(active);
        }
        self.exchange_state(queue);
        self.active_queue = Some(queue);
        self.apply_device_modes(self.modes)?;
        self.rectangles.restore();
        self.restore_shading_rate();
        super::groups::targets::bind_targets(self)
    }
    pub(crate) fn restore_shading_rate(&mut self) {
        self.shading_rate
            .restore(self.draws.recorder(), &mut self.recorder_has_rates);
    }
    /// Makes the bound targets' views again when a host image was created again for new views
    /// since the last refresh.
    ///
    /// # Errors
    /// Returns the error of a target's view.
    pub(crate) fn refresh_widened(&mut self) -> Result<(), HostDriverError> {
        if self.draws.images.take_widened() {
            self.resolve_views()?;
        }
        Ok(())
    }
    /// Runs a draw or dispatch with `run`, after refreshing the views of host images created
    /// again, and again when its own resolution created one again.
    ///
    /// # Errors
    /// Returns the error of `run` or of a refreshed view.
    pub(crate) fn run_resolved(
        &mut self,
        mut run: impl FnMut(&mut Self) -> Result<crate::draw::Outcome, HostDriverError>,
    ) -> Result<(), HostDriverError> {
        loop {
            self.refresh_widened()?;
            if let crate::draw::Outcome::Recorded = run(self)? {
                return Ok(());
            }
        }
    }
    /// A formerly separate image now shares another surface. Refresh the views the queues kept.
    #[cold]
    fn resolve_views(&mut self) -> Result<(), HostDriverError> {
        for queue in &mut self.queues {
            queue.shading_rate.resolve_again(&mut self.draws)?;
            queue.targets.invalidate_views();
        }
        if self.shading_rate.resolve_again(&mut self.draws)? {
            self.restore_shading_rate();
        }
        crate::groups::targets::resolve_again(self)
    }
    fn exchange_state(&mut self, queue: u32) {
        let state = &mut self.queues[queue as usize];
        self.draws.exchange_bindings(&mut state.draws);
        std::mem::swap(&mut self.rectangles, &mut state.rectangles);
        std::mem::swap(&mut self.shading_rate, &mut state.shading_rate);
        std::mem::swap(&mut self.targets, &mut state.targets);
        std::mem::swap(&mut self.copy_strides, &mut state.copy_strides);
    }
    /// Selects the batch's captured resources while its queue runs.
    fn queued_steps(
        &mut self,
        queue: u32,
        steps: &mut Steps,
        context: &mut HostDriverContext<'_>,
    ) -> Result<bool, HostDriverError> {
        // Blocked batches capture the pool over each page before later resource work changes it.
        if let Steps::Recording(batch) = steps {
            batch
                .pool_pages
                .get_or_insert_with(|| self.draws.pools.pool_pages());
        }
        if self.queues[queue as usize].blocked {
            return Ok(false);
        }
        // The batch's pools resolve the loads of its refresh points, the first one included.
        steps.exchange_pools(&mut self.draws.pools);
        let progress = (|| {
            if let Steps::Recording(batch) = steps {
                batch.skip_noops();
                if !batch.started && !batch.is_empty() {
                    self.draws.refresh_images(Refresh::Marks, SUBMIT_ENTRY)?;
                    batch.started = true;
                }
            }
            match steps {
                Steps::Recording(batch) if batch.descriptors.is_some() => {
                    self.resume_descriptors(queue, batch, context)
                }
                Steps::Recording(batch) => self.run_batch(queue, batch, context),
                Steps::Inline { step, .. } => self.run_inline(queue, step, context),
            }
        })();
        steps.exchange_pools(&mut self.draws.pools);
        progress
    }

    /// An older registration is needed only after the queue's leading waits succeed.
    #[cold]
    fn resume_descriptors(
        &mut self,
        queue: u32,
        batch: &mut Batch,
        context: &mut HostDriverContext<'_>,
    ) -> Result<bool, HostDriverError> {
        self.switch_queue(queue)?;
        let mut progress = false;
        batch.skip_noops();
        while batch.next_chunk < batch.plan.chunks.len() {
            let ExecChunk::Wait(wait) = batch.plan.chunks[batch.next_chunk] else {
                break;
            };
            self.retire_address_stores_if_needed()?;
            self.draws.end_render_condition()?;
            if !self.wait_reached(&batch.waits[wait as usize], SUBMIT_ENTRY)? {
                self.draws.commit_updates()?;
                self.queues[queue as usize].blocked = true;
                return Ok(progress);
            }
            batch.next_chunk += 1;
            batch.skip_noops();
            progress = true;
        }
        let mut saved = batch
            .descriptors
            .take()
            .expect("a pending registration was replaced");
        self.draws.exchange_descriptors(&mut saved);
        let result = self.run_batch(queue, batch, context);
        self.draws.exchange_descriptors(&mut saved);
        if batch.is_empty() {
            if saved.release(&mut self.draws.images) {
                self.resolve_views()?;
            }
        } else {
            batch.descriptors = Some(saved);
        }
        result.map(|ran| progress || ran)
    }

    /// Runs a command-buffer batch's flat execution chunks until complete or parked on a wait.
    fn run_batch(
        &mut self,
        queue: u32,
        batch: &mut Batch,
        context: &mut HostDriverContext<'_>,
    ) -> Result<bool, HostDriverError> {
        self.draws.begin_submission_sync();
        self.switch_queue(queue)?;
        self.retire_address_stores_if_needed()?;
        let mut progress = false;
        while batch.next_chunk < batch.plan.chunks.len() {
            if self.stopping() {
                return Ok(progress);
            }
            match batch.plan.chunks[batch.next_chunk] {
                ExecChunk::Flat(flat) => {
                    let flat = &batch.plan.flats[flat as usize];
                    self.execute_slice(&flat.words, &flat.data, context)?;
                }
                ExecChunk::Slice { recording, span } => {
                    let storage = &batch.plan.recordings[recording as usize].storage;
                    self.execute_slice(
                        &storage.words[span.start as usize..span.end as usize],
                        &storage.data[span.data as usize..span.data_end as usize],
                        context,
                    )?;
                }
                ExecChunk::Deferred {
                    recording,
                    command,
                    data_start,
                    data_end,
                } => {
                    let command = batch.plan.recordings[recording as usize].command(command);
                    let Some(Run::Deferred { execute, .. }) =
                        self.runs[usize::from(command.entry())]
                    else {
                        unreachable!("a deferred step names a deferred bind");
                    };
                    // A deferred bind runs as a state update (`Run::Deferred`).
                    self.engine_commands = true;
                    execute(
                        self,
                        command,
                        &batch.deferred[data_start as usize..data_end as usize],
                        context,
                    )?;
                }
                ExecChunk::Fence(fence) => {
                    self.retire_address_stores_if_needed()?;
                    self.draws.end_render_condition()?;
                    let (value, dependency) = &batch.fences[fence as usize];
                    self.fence(*value, dependency.clone())?;
                    if self.draws.pools.has_deferred_binds() {
                        self.draws.send_deferred_binds()?;
                    }
                }
                ExecChunk::Release(release) => {
                    self.retire_address_stores_if_needed()?;
                    self.draws.end_render_condition()?;
                    let release = batch.releases[release as usize];
                    let (value, dependency) = &batch.fences[release.fence as usize];
                    self.release(release, (*value, dependency.clone()), context)?;
                    self.submissions.sync_executed(queue);
                    if self.draws.pools.has_deferred_binds() {
                        self.draws.send_deferred_binds()?;
                    }
                }
                ExecChunk::Wait(wait) => {
                    self.retire_address_stores_if_needed()?;
                    self.draws.end_render_condition()?;
                    if !self.wait_reached(&batch.waits[wait as usize], SUBMIT_ENTRY)? {
                        self.draws.commit_updates()?;
                        self.queues[queue as usize].blocked = true;
                        return Ok(progress);
                    }
                    if self.draws.pools.has_deferred_binds() {
                        self.draws.send_deferred_binds()?;
                    }
                }
                ExecChunk::Skip => {}
            }
            batch.next_chunk += 1;
            progress = true;
        }
        Ok(progress)
    }

    /// Runs a single inline queue operation (`Present`, `Flush`, `Fence`, or `Wait`).
    fn run_inline(
        &mut self,
        queue: u32,
        slot: &mut Option<InlineStep>,
        context: &mut HostDriverContext<'_>,
    ) -> Result<bool, HostDriverError> {
        self.draws.begin_submission_sync();
        self.switch_queue(queue)?;
        self.retire_address_stores_if_needed()?;
        let Some(step) = slot.take() else {
            return Ok(false);
        };
        if !matches!(step, InlineStep::Flush) {
            self.draws.end_render_condition()?;
        }
        match step {
            InlineStep::Present {
                token,
                address,
                fence,
            } => {
                let refresh = self
                    .draws
                    .images
                    .presented_surface(address)
                    .map_or(Refresh::Marks, Refresh::Present);
                self.draws.refresh_images(refresh, PRESENT_ENTRY)?;
                if let Some((value, dependency)) = fence {
                    // The presentation's completion reaches the value that the acquire
                    // syncs of the window's textures wait for.
                    dependency.mark_executed();
                    self.pending_fences.push(value);
                    self.complete(None)?;
                } else if !self.pending_fences.is_empty()
                    || self.completion_issued == self.presented_completions
                {
                    // The executor's state kept until a completion retires at least once
                    // a frame, also for a game that issues no fences.
                    self.complete(None)?;
                } else {
                    // A presentation without a fence value hands its work over without a
                    // completion when one was issued since the last presentation.
                    self.draws.hand_over()?;
                    self.epoch_opened_at = None;
                }
                if self.draws.on_present()? {
                    self.resolve_views()?;
                }
                self.draws.refresh_eager_image_arrays(context)?;
                self.presented_completions = self.completion_issued;
                let state = &mut self.queues[queue as usize];
                state.present = token;
                state.present_epoch = self.draws.recorder().handed_over();
            }
            InlineStep::Flush => {
                if !self.timeline.has_arrived()
                    && self.work.is_empty()
                    && self.draws.recorder().has_recorded()
                {
                    let handed = self.draws.recorder().handed_over();
                    let gpu_idle = self
                        .parts
                        .as_ref()
                        .is_none_or(|parts| parts.ran_through(handed));
                    if gpu_idle
                        || self.pending_event_release
                        || self.pending_fence_waited()
                        || self
                            .epoch_opened_at
                            .is_some_and(|t| t.elapsed() >= RECORDED_EPOCH_WINDOW)
                    {
                        if !self.pending_fences.is_empty() {
                            self.complete(None)?;
                        } else {
                            self.draws.hand_over()?;
                            self.epoch_opened_at = None;
                        }
                    }
                }
            }
            InlineStep::Fence { value, dependency } => self.fence(value, dependency)?,
            InlineStep::Wait(wait) => {
                if !self.wait_reached(&wait, "nvnQueueWaitSync")? {
                    self.draws.commit_updates()?;
                    *slot = Some(InlineStep::Wait(wait));
                    self.queues[queue as usize].blocked = true;
                    return Ok(false);
                }
            }
        }
        if self.draws.pools.has_deferred_binds() {
            self.draws.send_deferred_binds()?;
        }
        Ok(true)
    }
    fn wait_reached(&mut self, wait: &Wait, entry: &'static str) -> Result<bool, HostDriverError> {
        let reached = match wait {
            Wait::Event(acquire) => self.acquire(*acquire)?,
            Wait::GuestSync(acquire) => acquire.reached(),
            Wait::HostSync(dependency) => dependency.executed(),
        };
        if reached {
            let queue = self.active_queue.expect("a queue runs its wait");
            self.submissions.sync_executed(queue);
            // The game may have waited on a fence and written with the CPU before this release.
            self.retire_completions()?;
            // The work after a wait follows the work the waited sync or event follows.
            self.draws.operand_writes.order_address_stores();
            if matches!(wait, Wait::GuestSync(_)) {
                // An engine can publish writes before it advances the syncpoint.
                self.draws.refresh_images(Refresh::Marks, entry)?;
            }
        }
        Ok(reached)
    }
    /// The value of the event word at `storage` in command order: the one the executor's last
    /// release there wrote while the word's memory may lack it, the memory's otherwise.
    fn event_value(&mut self, storage: EventStorage) -> Result<EventValue, HostDriverError> {
        let released = self.event_words.get(storage);
        if let Some(word) = released
            && word.completion > self.completion_retired.get()
        {
            return Ok(EventValue {
                word: word.released.value,
                from_memory: false,
            });
        }
        self.draws
            .sync_pool_host_readable_completed(Some(storage.pool), storage.address, 4)?;
        if let Some(word) = released {
            // A later GPU write to the word's page can hold back the page's save.
            self.event_words.remove(storage);
            self.draws
                .pools
                .save_released_word(storage.pool, storage.address, word.released)?;
        }
        // The width bounds the value to 32 bits.
        let word = self
            .memory
            .device_view()
            .atomic_read_untracked(storage.address, 4)? as u32;
        Ok(EventValue {
            word,
            from_memory: true,
        })
    }
    /// A command buffer's event release: the GPU writes the event word in its pool's memory,
    /// then the release's fence follows.
    fn release(
        &mut self,
        release: ReleaseStep,
        completion: (u64, Dependency),
        context: &mut HostDriverContext<'_>,
    ) -> Result<(), HostDriverError> {
        const ENTRY: &str = "nvnCommandBufferSignalEvent";
        let event = release.release;
        let result = match event.mode {
            0 => event.value,
            _ => self
                .event_value(event.storage)?
                .word
                .wrapping_add(event.value),
        };
        self.meet_parked_events(
            event.storage.address,
            EventValue {
                word: result,
                from_memory: false,
            },
        );
        // An idle top-of-pipe release can write directly to storage before later submissions.
        if release.location == 0
            && !self.engine_commands
            && self.engine_fence.as_ref().is_none_or(Dependency::reached)
        {
            self.draws.ensure_pool_host_readable(
                Some(event.storage.pool),
                event.storage.address,
                4,
            )?;
            self.memory
                .device_view()
                .atomic_update(event.storage.address, 4, |_| u64::from(result))?;
            self.event_words.remove(event.storage);
        } else {
            // The event word follows the updates before it in command order.
            self.draws.commit_updates()?;
            // The bound targets render on, and each draw to a block target has it copied again.
            self.draws.copy_out_block_targets()?;
            let word = (event.storage.address, 4);
            self.draws.save_rendered_storage(word)?;
            let range = self
                .draws
                .buffer_range(word, 1, Access::Written, ENTRY, context)?;
            self.draws.send_writes();
            // The guest can see the event before the epoch is handed over. The call that reads
            // it protects the storage of images (`OpenSaves::protect_released`).
            self.draws.pools.rearm_incomplete_saves()?;
            self.draws.release_event(&range, result);
            let epoch = self.draws.recorder().epoch();
            self.draws.storage_written(word, ENTRY)?;
            // The width bounds the value to 32 bits.
            let replaced = self
                .memory
                .device_view()
                .atomic_read_untracked(event.storage.address, 4)? as u32;
            self.event_words.insert(
                event.storage.pool,
                EventWord {
                    address: event.storage.address,
                    released: ReleasedWord {
                        value: result,
                        replaced,
                        epoch,
                    },
                    completion: self.completion_issued + 1,
                },
            );
        }
        let (value, dependency) = completion;
        self.pending_event_release = true;
        self.fence(value, dependency)
    }
    /// Meets the event waits parked on the word at `address` that `value`, written to the word
    /// now, satisfies.
    fn meet_parked_events(&mut self, address: u64, value: EventValue) {
        for queue in &mut self.queues {
            if let Some(parked) = &mut queue.parked_event
                && parked.met.is_none()
                && parked.acquire.storage.address == address
                && parked.acquire.satisfied_by(value.word)
            {
                parked.met = Some(value);
            }
        }
    }
    /// A command buffer's wait for an event; false while the event's value does not satisfy
    /// it, which a later release by the CPU or another queue changes.
    /// Commands after it are submitted after the release's, on the one queue.
    fn acquire(&mut self, acquire: Acquire) -> Result<bool, HostDriverError> {
        let queue = self.active_queue.expect("a queue runs its wait") as usize;
        let parked = self.queues[queue]
            .parked_event
            .take()
            .filter(|parked| parked.acquire == acquire);
        let cpu_signals = acquire.cpu_signals;
        if parked.is_none() && cpu_signals == CpuSignals::FromFirstLook {
            self.submissions.published_waits.publish(queue, acquire);
        }
        // When both met the wait, the CPU signal's value is taken so the refresh below runs.
        let signaled = (cpu_signals != CpuSignals::Never)
            .then(|| self.submissions.published_waits.met(queue))
            .flatten()
            .map(|word| EventValue {
                word,
                from_memory: true,
            });
        let value = match signaled.or(parked.and_then(|parked| parked.met)) {
            Some(value) => value,
            None => self.event_value(acquire.storage)?,
        };
        if !acquire.satisfied_by(value.word) {
            self.queues[queue].parked_event = Some(ParkedEvent { acquire, met: None });
            return Ok(false);
        }
        if cpu_signals != CpuSignals::Never {
            self.submissions.published_waits.withdraw(queue);
        }
        // If the CPU can signal the event and its value comes from guest memory, the guest
        // may have written texture storage before signaling it.
        if value.from_memory && cpu_signals != CpuSignals::Never {
            self.draws.begin_submission_sync();
            self.draws.refresh_images(Refresh::Marks, SUBMIT_ENTRY)?;
        }
        Ok(true)
    }
    /// Applies the device's depth mode and window origin, which the game may change between
    /// submissions. A process with several devices whose modes differ is not supported.
    fn apply_device_modes(&mut self, modes: DeviceModes) -> Result<(), HostDriverError> {
        let DeviceModes {
            depth: depth_mode,
            origin,
        } = modes;
        let depth_mode = match depth_mode {
            DEPTH_MODE_NEAR_IS_MINUS_W => DepthMode::MinusOneToOne,
            DEPTH_MODE_NEAR_IS_ZERO => DepthMode::ZeroToOne,
            mode => {
                return Err(unsupported(
                    "nvnDeviceSetDepthMode",
                    format!("depth mode {mode}"),
                ));
            }
        };
        let origin = match origin {
            WINDOW_ORIGIN_LOWER_LEFT => Origin::LowerLeft,
            WINDOW_ORIGIN_UPPER_LEFT => Origin::UpperLeft,
            origin => {
                return Err(unsupported(
                    "nvnDeviceSetWindowOriginMode",
                    format!("window origin {origin}"),
                ));
            }
        };
        self.draws.set_device_modes(depth_mode, origin);
        self.rectangles.set_origin(origin);
        Ok(())
    }
    /// Whether any coalesced fence in the current open epoch is being polled or waited on.
    fn pending_fence_waited(&self) -> bool {
        self.pending_fences
            .iter()
            .any(|&value| self.timeline.is_waited(value))
    }
    /// Records the fence sync point. Its completion advances `value`.
    fn fence(&mut self, value: u64, dependency: Dependency) -> Result<(), HostDriverError> {
        self.engine_commands = false;
        self.engine_fence = Some(dependency.clone());
        dependency.mark_executed();
        self.pending_fences.push(value);
        if self.draws.recorder().has_recorded() && self.epoch_opened_at.is_none() {
            self.epoch_opened_at = Some(HostInstant::now());
        }
        if self.pending_fence_waited()
            || self
                .epoch_opened_at
                .is_some_and(|t| t.elapsed() >= FENCED_EPOCH_WINDOW)
        {
            self.complete(None)?;
        }
        Ok(())
    }
    /// Issues the next completion, whose sync point follows the work sent so far, and the
    /// fence values it completes, if any.
    fn complete(&mut self, value: Option<u64>) -> Result<(), HostDriverError> {
        self.draws.commit_updates()?;
        self.signal_completion(value)
    }
    fn signal_completion(&mut self, value: Option<u64>) -> Result<(), HostDriverError> {
        // The copies belong to the epoch of the draws: a save counts these stored after its end.
        self.draws.copy_out_block_targets()?;
        let mut values = std::mem::take(&mut self.pending_fences);
        if let Some(value) = value {
            values.push(value);
        }
        self.pending_event_release = false;
        self.draws.stage_hot_pool_readbacks()?;
        let write_backs = self.draws.images.take_write_backs();
        let epoch = self.draws.recorder().hand_over_signalled()?;
        self.epoch_opened_at = None;
        self.draws.rearm_incomplete_saves()?;
        self.completion_issued += 1;
        self.completion_epoch = epoch;
        let sequence = self.completion_issued;
        let departures = self.draws.images.storage_departures();
        self.draws.operand_writes.issued(sequence, departures);
        self.draws.pools.issued(sequence);
        let reported = self
            .report_completions
            .back()
            .map_or(0, |entry| entry.reports);
        if self.reports > reported {
            let counter_reports = self.draws.recorder().counter_reports();
            self.report_completions.push_back(ReportCompletion {
                sequence,
                reports: self.reports,
                counter_reports,
            });
        }
        self.completions()?.push(Completion {
            epoch,
            sequence,
            values,
            write_backs,
        });
        Ok(())
    }
    /// Removes a finalized pool and its images after a completion of the work issued so far,
    /// which their buffers and ids outlive.
    fn release_pool(&mut self, id: u32, mut images: Vec<u32>) -> Result<Work, HostDriverError> {
        self.draws.commit_updates()?;
        if self.completion_issued == 0
            || self.draws.recorder().has_recorded()
            || self.draws.recorder().handed_over() > self.completion_epoch
            || !self.pending_fences.is_empty()
            || self.pending_event_release
            || self.draws.images.has_write_backs()
        {
            self.signal_completion(None)?;
        }
        self.event_words.release(id);
        let returned = self.draws.release_images(&mut images)?;
        for queue in &mut self.queues {
            queue.shading_rate.drop_released(&images);
            queue.targets.drop_released(&images);
        }
        if self.shading_rate.drop_released(&images) {
            self.restore_shading_rate();
        }
        if self.targets.drop_released(&images) {
            super::groups::targets::bind_targets(self)?;
        }
        let buffers = self.draws.release_pool(id)?;
        self.replace_saved_registrations(&images)?;
        for change in returned {
            self.change_descriptors(change)?;
        }
        Ok(Work::RetirePool {
            id,
            buffers,
            images,
            completion: self.completion_issued,
        })
    }
    /// Moves the registrations that submissions parked behind a pool's release saved, before later
    /// work replaced them, from its images `released`, sorted, to the images that took their place.
    fn replace_saved_registrations(&mut self, released: &[u32]) -> Result<(), HostDriverError> {
        let mut moved = Vec::new();
        for work in &mut self.work {
            if let Work::Commands {
                steps: Steps::Recording(batch),
                ..
            } = work
                && let Some(saved) = &mut batch.descriptors
            {
                saved.replace_released(released, &mut self.draws.images, &mut moved);
            }
        }
        for registration in &moved {
            self.draws
                .admit_view((&registration.texture, &registration.view))?;
        }
        if self.draws.images.take_widened() {
            self.resolve_views()?;
        }
        Ok(())
    }
    /// Deletes a retired pool's buffers and acknowledges its image ids, then its id.
    fn retire_pool(
        &mut self,
        id: u32,
        buffers: Vec<OwnedBuffer>,
        images: Vec<u32>,
    ) -> Result<(), HostDriverError> {
        for buffer in buffers {
            buffer.dispose()?;
        }
        if !images.is_empty() && self.submissions.released_images.push(images).is_err() {
            return Err(released_ids());
        }
        if self.submissions.released_pools.push(id).is_err() {
            return Err(released_ids());
        }
        Ok(())
    }
    fn completions(&mut self) -> Result<&Arc<Completions>, HostDriverError> {
        if self.completions.is_none() {
            let completions = watch_completions(
                self.parts
                    .clone()
                    .expect("the executor starts before its completions"),
                self.timeline.clone(),
                self.completion_retired.clone(),
                self.address_store_gate.clone(),
            )?;
            self.completions = Some(completions);
        }
        Ok(self
            .completions
            .as_ref()
            .expect("the completion queue is initialized"))
    }
    /// Sends any binds held by resource work before commands or retirement observe the memory.
    fn flush_deferred_binds(&mut self) -> Result<(), HostDriverError> {
        if self.draws.pools.has_deferred_binds() {
            self.draws.send_deferred_binds()?;
        }
        Ok(())
    }
    /// Applies a registration or pool change, for which the host image admits the registered view.
    fn change_descriptors(&mut self, change: DescriptorChange) -> Result<(), HostDriverError> {
        if let DescriptorChange::RegisterTexture { registration, .. } = &change {
            self.draws
                .admit_view((&registration.texture, &registration.view))?;
        }
        let ended = self.draws.apply_descriptors(change);
        if ended | self.draws.images.take_widened() {
            self.resolve_views()?;
        }
        Ok(())
    }
    fn resource_work(&mut self, work: Work) -> Result<Option<Work>, HostDriverError> {
        match work {
            Work::AddQueue(id) => {
                self.completions()?;
                if self.active_queue == Some(id) {
                    self.exchange_state(id);
                    self.active_queue = None;
                }
                if let Some(state) = self.queues.get_mut(id as usize) {
                    self.draws.release_queue_capture(&state.draws);
                    *state = QueueState {
                        present: state.present,
                        ..QueueState::new()
                    };
                } else {
                    self.queues.resize_with(id as usize + 1, QueueState::new);
                }
            }
            Work::DeviceModes(modes) => {
                self.modes = modes;
                self.apply_device_modes(modes)?;
            }
            Work::AddImage(image) => {
                self.completions()?;
                let (id, address, description) = (image.id, image.address, image.description);
                if self.draws.add_image(image)? {
                    self.resolve_views()?;
                }
                for change in self.draws.returned_registrations(id, address, &description) {
                    self.change_descriptors(change)?;
                }
            }
            Work::PlaceImageAgain(id) => {
                if self.draws.place_image_again(id) {
                    self.resolve_views()?;
                }
            }
            Work::Reback {
                images,
                mappings,
                finalized_virtual,
            } => {
                self.draws.map_buffer_storage(&mappings)?;
                if let Some(start) = finalized_virtual {
                    self.draws.pools.remove_virtual_pool(start);
                }
                if images.is_empty() {
                    return Ok(None);
                }
                self.draws.reback(&images)?;
                let mut rates_changed = false;
                let mut targets_changed = false;
                for change in &images {
                    for queue in &mut self.queues {
                        queue.shading_rate.remap(change, &mut self.draws)?;
                        queue.targets.remap(change, &mut self.draws)?;
                    }
                    rates_changed |= self.shading_rate.remap(change, &mut self.draws)?;
                    targets_changed |= self.targets.remap(change, &mut self.draws)?;
                }
                if rates_changed {
                    self.restore_shading_rate();
                }
                if targets_changed {
                    crate::groups::targets::bind_targets(self)?;
                }
            }
            Work::AddVirtualPool(range) => self.draws.pools.add_virtual_pool(range),
            Work::AddressVirtualPool(start) => self.draws.address_virtual_pool(start)?,
            Work::AddPool(pool) => {
                self.completions()?;
                // Updates waiting for their commit write the windows the pool may retire.
                self.draws.commit_updates()?;
                self.draws.add_buffer_pool(pool)?;
            }
            Work::ReleasePool { id, images } => {
                return self.release_pool(id, images).map(Some);
            }
            Work::RetirePool {
                id,
                buffers,
                images,
                completion,
            } => {
                if self.completion_retired.get() < completion {
                    return Ok(Some(Work::RetirePool {
                        id,
                        buffers,
                        images,
                        completion,
                    }));
                }
                self.retire_pool(id, buffers, images)?;
            }
            Work::Descriptors(change) => self.change_descriptors(change)?,
            Work::ProgramContent { id, bytes } => {
                self.draws.add_program_content(id, bytes);
            }
            Work::DropDlssNetwork(network_instance) => {
                self.draws.recorder().drop_fsr3_network(network_instance);
            }
            Work::Commands { .. } => {
                unreachable!("queue work is scheduled before resource work")
            }
        }
        Ok(None)
    }
}
/// The rate of the clock counter reports count in, in ticks a second: the GPU time the host
/// measures, which is the console's meaning, or the emulated GPU's fast GPU time.
#[cold]
fn report_ticks_per_second(clock: TimestampClock, gpu_time: GpuTime) -> u64 {
    let ticks = clock.ticks_per_second();
    match gpu_time {
        GpuTime::Real => ticks,
        GpuTime::Fast => ticks / FAST_GPU_TIME_DIVISOR,
    }
}
impl Executor {
    /// Whether the game is stopping: the executor runs no more of its work, which a loading game
    /// can queue seconds of.
    fn stopping(&self) -> bool {
        self.stopping.load(Ordering::Acquire)
    }
    /// Runs the queued work until none can progress, and ends the epoch.
    fn run_work(&mut self, context: &mut HostDriverContext<'_>) -> Result<(), HostDriverError> {
        // Work is taken before retirement is read: the completion thread retires a completion
        // before it signals the game's fence, so the work taken here follows every CPU write
        // made after a retired completion.
        self.timeline.look_for_work();
        self.submissions.take(&mut self.work);
        self.retire_completions()?;
        if !self.started {
            let timeline = self.timeline.clone();
            let wake = Box::new(move || timeline.wake_executor());
            self.parts = Some(self.draws.start(wake, self.stopping.clone(), context)?);
            self.draws
                .recorder()
                .start_reports(self.epoch, self.report_ticks_per_second)?;
            self.started = true;
        }
        for _ in 0..self.work.len() {
            if self.stopping() {
                return Ok(());
            }
            let work = self
                .work
                .pop_front()
                .expect("the pass keeps its work count");
            // New pools exist before any other work runs: work behind parked queue work runs
            // out of transport order.
            if matches!(work, Work::AddPool(_)) {
                if let Some(work) = self.resource_work(work)? {
                    self.work.push_back(work);
                } else {
                    self.submissions.retire();
                }
            } else {
                self.work.push_back(work);
            }
        }
        self.flush_deferred_binds()?;
        loop {
            let mut progress = false;
            for queue in &mut self.queues {
                queue.blocked = false;
            }
            let mut earlier_pending = false;
            for remaining in (0..self.work.len()).rev() {
                // Nothing runs the work left, nor reads what this pass recorded.
                if self.stopping() {
                    return Ok(());
                }
                let work = self
                    .work
                    .pop_front()
                    .expect("the pass keeps its work count");
                self.draws.end_render_condition()?;
                match work {
                    Work::Commands { queue, mut steps } => {
                        self.flush_deferred_binds()?;
                        progress |= self.queued_steps(queue, &mut steps, context)?;
                        if !steps.is_empty() {
                            self.work.push_back(Work::Commands { queue, steps });
                            earlier_pending = true;
                            continue;
                        }
                        if let Steps::Recording(batch) = steps {
                            self.submissions.recycle(queue, batch);
                        }
                        progress = true;
                    }
                    work @ (Work::ReleasePool { .. } | Work::DropDlssNetwork(_))
                        if earlier_pending =>
                    {
                        self.work.push_back(work);
                        continue;
                    }
                    work => {
                        let coalesce_binds = matches!(
                            work,
                            Work::AddPool(_)
                                | Work::ReleasePool { .. }
                                | Work::PlaceImageAgain(_)
                                | Work::Descriptors(_)
                                | Work::ProgramContent { .. }
                        );
                        if !coalesce_binds {
                            self.flush_deferred_binds()?;
                        }
                        if earlier_pending && let Work::Descriptors(change) = &work {
                            // Only the tail has been visited. Its batches were submitted before
                            // this registration, including batches behind another on their queue.
                            for pending in self.work.iter_mut().skip(remaining) {
                                if let Work::Commands {
                                    steps: Steps::Recording(batch),
                                    ..
                                } = pending
                                {
                                    batch.descriptors.get_or_insert_with(Box::default).capture(
                                        change,
                                        &self.draws.descriptors,
                                        &mut self.draws.images,
                                    );
                                }
                            }
                        }
                        if let Some(work) = self.resource_work(work)? {
                            self.work.push_back(work);
                            continue;
                        }
                        progress = true;
                    }
                }
                self.submissions.retire();
            }
            self.flush_deferred_binds()?;
            if !progress || self.work.is_empty() {
                break;
            }
        }
        // The executor ran out of work: end the epoch when an address write, event release,
        // waited pending fence, blocked queue command, idle GPU, or coalescing timeout needs
        // GPU progress without chopping frames into dozens of tiny submissions.
        let waiting = self.pending_fence_waited();
        let has_blocked_commands = self
            .work
            .iter()
            .any(|work| matches!(work, Work::Commands { .. }));
        let has_recorded = self.draws.recorder().has_recorded();
        let gpu_idle = if has_recorded || !self.pending_fences.is_empty() {
            let handed = self.draws.recorder().handed_over();
            self.parts
                .as_ref()
                .is_none_or(|parts| parts.ran_through(handed))
        } else {
            false
        };
        if self.draws.pools.address_access_unissued()
            && self.completion_retired.get() >= self.address_completion
        {
            self.draws.commit_updates()?;
            self.signal_completion(None)?;
            self.address_completion = self.completion_issued;
        } else if !self.pending_fences.is_empty()
            && (gpu_idle
                || self.pending_event_release
                || waiting
                || has_blocked_commands
                || self
                    .epoch_opened_at
                    .is_some_and(|t| t.elapsed() >= FENCED_EPOCH_WINDOW))
        {
            self.complete(None)?;
        } else if has_recorded
            && (gpu_idle
                || self.pending_event_release
                || has_blocked_commands
                || self
                    .epoch_opened_at
                    .is_some_and(|t| t.elapsed() >= RECORDED_EPOCH_WINDOW))
        {
            if !self.pending_fences.is_empty() {
                self.complete(None)?;
            } else {
                self.draws.hand_over()?;
                self.pending_event_release = false;
                self.epoch_opened_at = None;
            }
        } else if has_recorded {
            if self.epoch_opened_at.is_none() {
                self.epoch_opened_at = Some(HostInstant::now());
            }
            self.draws.recorder().publish();
        } else if !has_recorded && self.pending_fences.is_empty() {
            // A pool sync or save may have handed the epoch over during the run.
            self.epoch_opened_at = None;
        }
        self.submissions.signal_room();
        Ok(())
    }
}
impl HostDriverExecutor for Executor {
    fn run(
        &mut self,
        context: &mut HostDriverContext<'_>,
    ) -> Result<Option<HostInstant>, HostDriverError> {
        if let Some(failure) = self.timeline.failure() {
            return Err(Box::new(failure));
        }
        if self.stopping() {
            return Ok(None);
        }
        match self.run_work(context) {
            // The work met the end of the submissions.
            Err(_) if self.parts.as_ref().is_some_and(|parts| parts.stopped()) => return Ok(None),
            ran => ran?,
        }
        // A hand-over deferred for coalescing runs at the end of its window when no
        // work or completion comes first. The deadline names recorded work only, and
        // the end of a run hands recorded work over once the window since
        // `epoch_opened_at` has passed, so a run at or after a deadline hands the epoch
        // over and returns none or a later one: an expired deadline is never returned
        // twice.
        Ok(self
            .epoch_opened_at
            .filter(|_| self.draws.recorder().has_recorded())
            .map(|opened| opened + RECORDED_EPOCH_WINDOW))
    }
    fn frame_ready(&self, value: u64) -> bool {
        // The work that draws the frame may be left out.
        if self.stopping() {
            return false;
        }
        self.queues
            .get((value % MAX_QUEUES as u64) as usize)
            .is_some_and(|queue| {
                queue.present >= value
                    && self
                        .parts
                        .as_ref()
                        .is_none_or(|parts| parts.handled_or_wake(queue.present_epoch))
            })
    }
    fn frame(
        &mut self,
        address: u64,
        surface: &TextureInfo,
        _: &mut HostDriverContext<'_>,
    ) -> Result<Option<TextureView>, HostDriverError> {
        self.draws.admit_presented(address, surface.format)?;
        self.refresh_widened()?;
        self.draws.images.frame(address, surface)
    }
}

/// Starts the thread that prepares the reaches submissions queue in `recordings`.
fn spawn_reach_preparer(
    recordings: &Arc<RecordingSnapshots>,
) -> Option<std::thread::JoinHandle<()>> {
    let recordings = recordings.clone();
    let spawned = std::thread::Builder::new()
        .name("Nvn.Preparation".into())
        .spawn(move || {
            let mut pending = VecDeque::new();
            while recordings.wait_pending(&mut pending) {
                while let Some(target) = pending.pop_front() {
                    if recordings.preparation_stopped()
                        || commands::prepare(&recordings, target, || {
                            recordings.preparation_stopped()
                        })
                    {
                        return;
                    }
                }
            }
        });
    spawned
        .inspect_err(|error| {
            log::warn!(target: "Nvn", "the reach preparation thread did not start: {error}");
        })
        .ok()
}

/// Each resource work item and fence slot owns at most one completion. The executor also keeps
/// one run-end address completion in flight. The transport takes a power of two.
const COMPLETION_CAPACITY: usize =
    (WORK_CAPACITY + crate::timeline::FENCE_SLOTS + 1).next_power_of_two();
struct Completions {
    work: Transport<Completion>,
    stopped: AtomicBool,
    sleeping: AtomicBool,
    thread: OnceLock<std::thread::Thread>,
}
impl Drop for Executor {
    fn drop(&mut self) {
        self.recordings.stop_preparing();
        if let Some(handle) = self.reach_preparer.take()
            && handle.join().is_err()
        {
            log::error!(target: "Nvn", "the reach preparation thread panicked");
        }
        self.address_store_gate.close();
        if let Some(completions) = &self.completions {
            completions.stopped.store(true, Ordering::Release);
            completions.notify();
        }
    }
}

/// A sync point the completion thread waits for, and the fence values it completes; empty for a
/// completion that only retires the resources of the work before it.
struct Completion {
    /// The epoch the completion follows, on the driver's timeline.
    epoch: u64,
    sequence: u64,
    values: smallvec::SmallVec<[u64; 8]>,
    /// The image write-backs staged in this epoch or earlier ones since the previous
    /// completion. They run before the retirement and the values, so every wait that the
    /// completion ends finds their texels in guest memory.
    write_backs: Vec<StagedWriteBack>,
}

impl Completions {
    fn notify(&self) {
        // Order ring publication before the load paired with the worker's sleep store.
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.sleeping.load(Ordering::SeqCst) {
            self.thread
                .get()
                .expect("the worker thread is registered")
                .unpark();
        }
    }
    fn push(&self, completion: Completion) {
        assert!(
            self.work.push(completion).is_ok(),
            "completion capacity covers work, fences and address retirement"
        );
        self.notify();
    }
}

/// Waits for the driver's epochs on a separate thread, parked while no completion is queued.
/// GPU writes reach process memory through the barrier that ends each part, so a completion
/// moves no bytes.
fn watch_completions(
    parts: Arc<Parts>,
    timeline: Arc<Timeline>,
    retired: Arc<Retired>,
    address_store_gate: Arc<AddressStoreGate>,
) -> std::io::Result<Arc<Completions>> {
    let completions = Arc::new(Completions {
        work: Transport::new(COMPLETION_CAPACITY),
        stopped: AtomicBool::new(false),
        sleeping: AtomicBool::new(false),
        thread: OnceLock::new(),
    });
    let worker = completions.clone();
    let thread = std::thread::Builder::new()
        .name("Nvn.Fences".into())
        .spawn(move || {
            let _unwind = Retired::unwind_guard(&timeline);
            let mut ended = false;
            loop {
                let completion = match worker.work.pop() {
                    Some(completion) => completion,
                    None => {
                        // The second read closes the empty-ring to sleeping transition.
                        worker.sleeping.store(true, Ordering::SeqCst);
                        std::sync::atomic::fence(Ordering::SeqCst);
                        let completion = worker.work.pop();
                        if completion.is_none() && !worker.stopped.load(Ordering::Acquire) {
                            std::thread::park();
                        }
                        worker.sleeping.store(false, Ordering::SeqCst);
                        match completion {
                            Some(completion) => completion,
                            None if worker.stopped.load(Ordering::Acquire) => break,
                            None => continue,
                        }
                    }
                };
                if ended {
                    continue;
                }
                let written = parts
                    .wait(completion.epoch)
                    .map_err(|error| -> HostDriverError { Box::new(error) })
                    .and_then(|()| {
                        completion
                            .write_backs
                            .iter()
                            .try_for_each(StagedWriteBack::write)
                    });
                match written {
                    Ok(()) => {
                        retired.retire(completion.sequence);
                        if address_store_gate.needs_wait(completion.sequence) {
                            timeline.wake_executor();
                            address_store_gate.wait_retired(completion.sequence);
                        }
                        timeline.complete(&completion.values);
                        timeline.wake_executor();
                    }
                    // No fence completes any more. The guest threads that wait for one end with
                    // the game.
                    Err(_) if parts.stopped() => {
                        address_store_gate.close();
                        ended = true;
                    }
                    Err(error) => {
                        address_store_gate.close();
                        timeline.fail(
                            completion.values.first().copied().unwrap_or(u64::MAX),
                            error,
                        );
                        ended = true;
                    }
                }
            }
        })?;
    completions
        .thread
        .set(thread.thread().clone())
        .expect("one completion worker");
    Ok(completions)
}

/// The execution of an entry whose commands no span holds: a recording places them in its plan.
fn outside_span(
    _: &mut Executor,
    _: &Command,
    _: &[u8],
    _: &mut HostDriverContext<'_>,
) -> Result<(), HostDriverError> {
    unreachable!("a span holds only ordinary commands")
}

/// The first `N` floats of `data`.
pub(crate) fn floats<const N: usize>(data: &[u8]) -> [f32; N] {
    std::array::from_fn(|index| {
        f32::from_le_bytes(data[index * 4..index * 4 + 4].try_into().unwrap())
    })
}
/// `NVNdepthMode` and `NVNwindowOriginMode`.
const DEPTH_MODE_NEAR_IS_MINUS_W: u32 = 0;
const DEPTH_MODE_NEAR_IS_ZERO: u32 = 1;
const WINDOW_ORIGIN_LOWER_LEFT: u32 = 0;
const WINDOW_ORIGIN_UPPER_LEFT: u32 = 1;

/// The error of a submission whose recordings could not be reached; an ended recording has
/// logged its own.
#[cold]
fn unreached_error(
    call: &mut jinnxd_cpu::guest::HostCall<'_>,
    unreached: Unreached,
) -> jinnxd_cpu::guest::HostCallFailed {
    match unreached {
        Unreached::Failed => jinnxd_cpu::guest::HostCallFailed,
        Unreached::Ended => commands::ended_place(),
        Unreached::TooDeep => call.fail(unsupported(
            SUBMIT_ENTRY,
            format!("calls nested deeper than {MAX_CALL_DEPTH}"),
        )),
        Unreached::TooMany => call.fail(too_many_chunks()),
    }
}
#[cold]
fn too_many_chunks() -> HostDriverError {
    unsupported(
        SUBMIT_ENTRY,
        format!("more than {MAX_BATCH_CHUNKS} execution chunks or recordings they name"),
    )
}
/// `entry` is the entry index a host call carries (`HostCall::data`).
#[cold]
fn work_capacity(entry: u64) -> HostDriverError {
    unsupported(
        super::entries::name(entry as usize),
        "more than 16384 outstanding work items",
    )
}
/// `entry` is the entry index a host call carries (`HostCall::data`).
#[cold]
fn queue_slots(entry: u64) -> HostDriverError {
    unsupported(super::entries::name(entry as usize), "more than 256 queues")
}
#[cold]
fn released_ids() -> HostDriverError {
    unsupported(
        "nvnMemoryPoolFinalize",
        "more than 16384 finalized pools awaiting reuse",
    )
}
