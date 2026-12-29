use super::{StaticProgram, StaticProgramFile, prepared::Prewarmer};
use crate::shader_session::TranslationTarget;
use jinnxd_shader::spirv;
use jinnxd_shader::{
    AlphaTest, BindingPolicy, CompilationInput, CompileOptions, GraphicsState, HostCapabilities,
    InputTopology, ResourceCapture, Stage, StageCapture, StageParameters, Tessellation, TextureKey,
    TransformFeedback,
};
use jinnxd_vulkan::{
    Error,
    compute::{
        CompileRejectReason, ComputeCompiler, PrewarmRecord, PrewarmStore, ProgramCompileTicket,
        ProgramSource, ProgramStatus, ShaderCacheHandle, SourcesPrepared, StoredProgram,
    },
};
use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    time::Duration,
};

#[derive(Clone, Debug, Default)]
pub struct PrewarmProgress {
    pub prepared_programs: usize,
    pub failed_programs: usize,
    pub total_programs: usize,
    /// Programs read and captured.
    pub translated_programs: usize,
}
/// Bounds for one prewarm path, counted in programs. A program's texture-array
/// variant counts as a separate program.
#[derive(Clone, Copy)]
pub(crate) struct PrewarmBounds {
    /// Captured programs waiting for the GPU thread.
    queued: usize,
    /// Programs the GPU thread admitted and polls.
    creating: usize,
    /// Programs from their push to the GPU thread to the end of their
    /// creation.
    total: usize,
}
impl PrewarmBounds {
    /// Allows one program between queueing and completion; the worker can
    /// read and capture the next pair while it compiles.
    pub(crate) const BACKGROUND: Self = Self {
        queued: 1,
        creating: 1,
        total: 1,
    };
    pub(crate) fn creating(&self) -> usize {
        self.creating
    }
    /// Allows `max(2, available_parallelism)` programs in creation and twice
    /// that many captured programs queued.
    pub(crate) fn prepare() -> Self {
        let creating = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .max(2);
        Self {
            queued: 2 * creating,
            creating,
            total: usize::MAX,
        }
    }
}
/// The graphics state a program is translated with, and whether its storage
/// buffers are unaligned.
type ProgramState = (GraphicsState, bool);
/// The graphics state the prewarm translates its programs with.
pub(crate) enum PrewarmState {
    /// Uses the state selected from programs loaded at startup.
    Fixed(GraphicsState, bool),
    /// Reads the background prewarm state for each program once at least sixteen
    /// programs have been observed.
    Learned,
}
/// A program identifier in the static programs file.
type ProgramId = u64;
/// A captured program waiting for admission on the GPU thread.
struct Captured {
    id: ProgramId,
    program: StaticProgram,
    array: bool,
    state: ProgramState,
    prepared: SourcesPrepared,
}
/// What the feed made of a static program.
enum Capture {
    New(Box<Captured>),
    /// The store holds the program under another identifier.
    Stored {
        id: ProgramId,
        program: StoredProgram,
        /// The program and its state, when it also needs its texture-array variant.
        array: Option<Box<(StaticProgram, ProgramState)>>,
    },
    Failed(ProgramId, String),
}
struct Pending {
    id: ProgramId,
    program: StaticProgram,
    array: bool,
    state: ProgramState,
    ticket: ProgramCompileTicket,
}
/// Sends prepared records through a bounded queue to the store writer.
/// The capacity is four times the program creation bound. Failures are
/// stored by the thread that receives them.
struct StoreWriter {
    store: Arc<PrewarmStore>,
    programs: Option<std::sync::mpsc::SyncSender<(ProgramId, PrewarmRecord)>>,
    thread: Option<std::thread::JoinHandle<std::io::Result<()>>>,
}
impl StoreWriter {
    fn start(
        store: Arc<PrewarmStore>,
        exchange: Arc<Exchange>,
        capacity: usize,
    ) -> std::io::Result<Self> {
        let (programs, received) = std::sync::mpsc::sync_channel(capacity);
        let writes = store.clone();
        let thread = std::thread::Builder::new()
            .name("GPU.ShaderPrewarmStore".into())
            .spawn(move || {
                for (id, record) in received {
                    if let Err(error) = writes.add_program(id, record) {
                        log::error!(target: "Gpu", "Shader prewarm stopped: {error}");
                        cancel(&exchange);
                        return Err(error);
                    }
                }
                Ok(())
            })?;
        Ok(Self {
            store,
            programs: Some(programs),
            thread: Some(thread),
        })
    }
    fn write(&self, exchange: &Exchange, finished: Finished) {
        match finished {
            Finished::Program(id, record) => {
                if let Some(programs) = &self.programs {
                    // A writer that stopped already cancelled the prewarm.
                    let _stopped = programs.send((id, record)).is_err();
                }
            }
            Finished::Name(id, program) => {
                self.check(exchange, self.store.add_name(id, &program));
            }
            Finished::Failure(id, reason) => {
                self.check(exchange, self.store.add_failure(id, &reason));
            }
        }
    }
    fn check(&self, exchange: &Exchange, stored: std::io::Result<()>) {
        if let Err(error) = stored {
            log::error!(target: "Gpu", "Shader prewarm stopped: {error}");
            exchange.lock().store_error = Some(error);
            cancel(exchange);
        }
    }
    /// Closes the queue and joins the store writer.
    fn finish(&mut self) -> std::io::Result<()> {
        self.programs = None;
        let Some(thread) = self.thread.take() else {
            return Ok(());
        };
        thread
            .join()
            .map_err(|_| std::io::Error::other("shader prewarm store writer panicked"))?
    }
}
/// A created program or a failure handed to the prewarm worker for storage.
enum Finished {
    Program(ProgramId, PrewarmRecord),
    /// A program the store holds under another identifier.
    Name(ProgramId, StoredProgram),
    Failure(ProgramId, String),
}
/// Work and completion queues shared by the feed and the GPU thread.
#[derive(Default)]
struct Exchange {
    state: Mutex<ExchangeState>,
    /// Room in the queue, a finished program or a texture-array variant.
    wake: Condvar,
    /// Only cancellation: the feed's wait for a learned state.
    stop: Condvar,
}
#[derive(Default)]
struct ExchangeState {
    to_create: VecDeque<Captured>,
    /// Programs whose source samples textures, with the state used to prepare
    /// them. Their texture-array variants reuse that same state.
    arrays: VecDeque<(ProgramId, StaticProgram, ProgramState)>,
    /// Programs and failures for the worker to store.
    to_store: VecDeque<Finished>,
    /// Programs the feed took and has not pushed yet.
    capturing: usize,
    /// Programs pushed and not yet created.
    in_flight: usize,
    read: usize,
    cancelled: bool,
    store_error: Option<std::io::Error>,
    progress: PrewarmProgress,
    /// Skipped programs counted by reason.
    skipped: BTreeMap<String, usize>,
}
impl ExchangeState {
    fn finished(&self) -> bool {
        self.cancelled
            || (self.read == self.progress.total_programs
                && self.capturing == 0
                && self.in_flight == 0
                && self.arrays.is_empty())
    }
    fn fail(&mut self, reason: String) {
        self.progress.failed_programs += 1;
        *self.skipped.entry(reason).or_default() += 1;
    }
    /// Skip reasons sorted by count, most frequent first.
    fn skipped(&self) -> String {
        let mut reasons: Vec<_> = self.skipped.iter().collect();
        reasons.sort_by(|a, b| b.1.cmp(a.1));
        if reasons.is_empty() {
            return "none".into();
        }
        reasons
            .iter()
            .map(|(reason, count)| format!("{reason} {count}"))
            .collect::<Vec<_>>()
            .join(", ")
    }
}
impl Exchange {
    fn lock(&self) -> MutexGuard<'_, ExchangeState> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }
}
/// Prepares pairs from a static programs file on a worker and admits them on
/// the GPU thread. Pairs already in `store` are skipped, by their identifier or
/// by a program that `prewarmer` finds the same. With a learned `state` the
/// worker stores each program and indexes it in `prewarmer`; with a fixed one,
/// for the prepare-shaders action, a thread of its own writes them.
pub(crate) fn static_prewarm(
    compiler: Arc<ComputeCompiler>,
    file: StaticProgramFile,
    store: Arc<PrewarmStore>,
    prewarmer: Arc<Prewarmer>,
    target: TranslationTarget,
    state: PrewarmState,
    bounds: PrewarmBounds,
) -> Result<(PrewarmFeed, StaticShaderPrewarmer), Error> {
    let device = compiler.native_device().ok_or(Error::InvalidComputeInput(
        "prewarm requires a native device",
    ))?;
    let exchange = Arc::new(Exchange::default());
    exchange.lock().progress.total_programs = file.program_count();
    let writer = match state {
        PrewarmState::Learned => None,
        PrewarmState::Fixed(..) => Some(
            StoreWriter::start(store.clone(), exchange.clone(), 4 * bounds.creating)
                .map_err(|error| Error::Message(format!("prewarm store writer: {error}")))?,
        ),
    };
    let feed = PrewarmFeed {
        exchange: exchange.clone(),
        compiler: compiler.clone(),
        file,
        parameters: match target {
            TranslationTarget::Emulated => Parameters::Emulated {
                host: device.capabilities().shader_host(),
                bindings: device.binding_policy(),
            },
            TranslationTarget::HostDriver(translation) => Parameters::HostDriver(translation),
        },
        state,
        bounds,
        cache_scope: None,
        store,
        prewarmer,
    };
    let prewarm = StaticShaderPrewarmer {
        compiler,
        exchange,
        pending: vec![],
        bounds,
        writer,
    };
    Ok((feed, prewarm))
}
/// What the feed captures next.
enum Work {
    Program(usize),
    Array(ProgramId, StaticProgram, ProgramState),
}
/// Reads each pair and captures its sources within the prewarm bounds.
/// Code for unread pairs stays on disk.
pub(crate) struct PrewarmFeed {
    compiler: Arc<ComputeCompiler>,
    exchange: Arc<Exchange>,
    file: StaticProgramFile,
    parameters: Parameters,
    state: PrewarmState,
    bounds: PrewarmBounds,
    cache_scope: Option<Option<ShaderCacheHandle>>,
    store: Arc<PrewarmStore>,
    prewarmer: Arc<Prewarmer>,
}
impl PrewarmFeed {
    pub(crate) fn with_cache_handle(mut self, cache: Option<ShaderCacheHandle>) -> Self {
        self.cache_scope = Some(cache);
        self
    }
    /// Feeds pairs until all of them are created or the prewarm or `stopped`
    /// cancels it.
    pub(crate) fn run(mut self, stopped: &dyn Fn() -> bool) {
        let mut processed = 0;
        while let Some(work) = self.next_work(stopped) {
            let position = match &work {
                Work::Program(index) => Some(index + 1),
                Work::Array(..) => None,
            };
            let Some(captured) = self.capture(work, stopped) else {
                return;
            };
            if !self.push(captured, position.is_some(), stopped) {
                return;
            }
            if let Some(position) = position {
                processed += 1;
                if self.is_background() && processed % LOG_INTERVAL == 0 {
                    self.log_progress(position);
                }
            }
        }
        if self.is_background() && !self.exchange.lock().cancelled && !stopped() {
            self.log_progress(self.file.program_count());
        }
    }
    /// Background prewarm learns its state from play; the prepare-shaders
    /// action uses a fixed state.
    fn is_background(&self) -> bool {
        matches!(self.state, PrewarmState::Learned)
    }
    fn log_progress(&self, position: usize) {
        let state = self.exchange.lock();
        log::info!(
            target: "Gpu",
            "Shader prewarm: {position}/{} programs, {} prepared this session, skipped: {}",
            state.progress.total_programs,
            state.progress.prepared_programs,
            state.skipped()
        );
    }
    /// The next program missing from the store, or a texture-array variant
    /// returned by the GPU thread. Stores completed work before selecting more;
    /// returns `None` once prewarming ends.
    fn next_work(&self, stopped: &dyn Fn() -> bool) -> Option<Work> {
        let mut state = self.exchange.lock();
        loop {
            if !state.to_store.is_empty() {
                let finished = std::mem::take(&mut state.to_store);
                drop(state);
                self.store_finished(finished);
                state = self.exchange.lock();
                continue;
            }
            if state.finished() || stopped() {
                return None;
            }
            if let Some((id, program, program_state)) = state.arrays.pop_front() {
                state.capturing += 1;
                return Some(Work::Array(id, program, program_state));
            }
            if state.read < state.progress.total_programs {
                let index = state.read;
                state.read += 1;
                let id = self.file.program_id(index);
                if self.store.is_processed(id) {
                    continue;
                }
                state.capturing += 1;
                return Some(Work::Program(index));
            }
            state = wait(&self.exchange.wake, state, Duration::from_millis(50));
        }
    }
    /// Stores programs and failures, and indexes stored background programs.
    /// A store write error cancels prewarming.
    fn store_finished(&self, finished: VecDeque<Finished>) {
        for finished in finished {
            let stored = match finished {
                Finished::Program(id, record) => self
                    .store
                    .add_program(id, record)
                    .map(|(stored, program)| self.prewarmer.index(stored, program)),
                Finished::Name(id, program) => self.store.add_name(id, &program),
                Finished::Failure(id, reason) => self.store.add_failure(id, &reason),
            };
            if let Err(error) = stored {
                log::error!(target: "Gpu", "Shader prewarm stopped: {error}");
                cancel(&self.exchange);
                return;
            }
        }
    }
    /// Reads and captures one program; `None` once the prewarm ends first.
    fn capture(&mut self, work: Work, stopped: &dyn Fn() -> bool) -> Option<Capture> {
        let (id, program, array, state) = match work {
            Work::Program(index) => {
                let state = if self.file.is_graphics(index) {
                    self.graphics_state(stopped)?
                } else {
                    (default_prewarm_state(), false)
                };
                (
                    self.file.program_id(index),
                    self.file
                        .read_program(index)
                        .map_err(|error| error.to_string()),
                    false,
                    state,
                )
            }
            Work::Array(id, program, state) => (id, Ok(program), true, state),
        };
        let capture = program.and_then(|program| {
            let (graphics, unaligned) = state.clone();
            let source = source(
                &program,
                graphics,
                self.parameters,
                array,
                unaligned,
                TransformFeedback::Disabled,
            )
            .map_err(|error| error.to_string())?;
            let source = match &self.cache_scope {
                Some(cache) => source.with_cache_handle(cache.clone()),
                None => source,
            };
            let input = source.captured_input().expect("guest source");
            if let Some((stored, inline)) = self.prewarmer.translation_of(input) {
                let array = !array && needs_array_variant(inline.translated());
                return Ok(Capture::Stored {
                    id,
                    program: stored,
                    array: array.then(|| Box::new((program, state))),
                });
            }
            let prepared = self
                .compiler
                .prepare_static(source)
                .map_err(|error| error.to_string())?;
            Ok(Capture::New(Box::new(Captured {
                id,
                program,
                array,
                state,
                prepared,
            })))
        });
        Some(capture.unwrap_or_else(|reason| Capture::Failed(id, reason)))
    }
    /// Waits for queue and in-flight capacity before pushing a captured program;
    /// returns false once prewarming ends.
    fn push(&self, captured: Capture, pair: bool, stopped: &dyn Fn() -> bool) -> bool {
        let mut state = self.exchange.lock();
        let captured = match captured {
            Capture::New(captured) => *captured,
            Capture::Stored { id, program, array } => {
                state.capturing -= 1;
                state.progress.translated_programs += usize::from(pair);
                if let Some(array) = array {
                    let (program, program_state) = *array;
                    state.arrays.push_back((id, program, program_state));
                }
                state.to_store.push_back(Finished::Name(id, program));
                self.exchange.wake.notify_all();
                return true;
            }
            Capture::Failed(id, reason) => {
                state.capturing -= 1;
                state.progress.translated_programs += usize::from(pair);
                state.fail(reason.clone());
                state.to_store.push_back(Finished::Failure(id, reason));
                self.exchange.wake.notify_all();
                return true;
            }
        };
        while state.to_create.len() >= self.bounds.queued || state.in_flight >= self.bounds.total {
            if state.cancelled || stopped() {
                return false;
            }
            state = wait(&self.exchange.wake, state, Duration::from_millis(50));
        }
        if state.cancelled {
            return false;
        }
        state.capturing -= 1;
        state.in_flight += 1;
        state.progress.translated_programs += usize::from(pair);
        state.to_create.push_back(captured);
        self.exchange.wake.notify_all();
        true
    }
    /// The state for the next program; `None` once the prewarm ends first.
    fn graphics_state(&self, stopped: &dyn Fn() -> bool) -> Option<ProgramState> {
        if let PrewarmState::Fixed(state, unaligned) = &self.state {
            return Some((state.clone(), *unaligned));
        }
        let mut state = self.exchange.lock();
        loop {
            if state.finished() || stopped() {
                return None;
            }
            if let Some(learned) = self.prewarmer.learned() {
                return Some(learned);
            }
            state = wait(&self.exchange.stop, state, LEARNED_STATE_RECHECK);
        }
    }
}
impl Drop for PrewarmFeed {
    /// Cancels prewarming if the feed panics so the GPU thread cannot wait
    /// for work that will never arrive.
    fn drop(&mut self) {
        if std::thread::panicking() {
            log::error!(target: "Gpu", "Shader prewarm stopped: the prewarm worker panicked");
            cancel(&self.exchange);
        }
    }
}
fn wait<'a>(
    condition: &Condvar,
    state: MutexGuard<'a, ExchangeState>,
    timeout: Duration,
) -> MutexGuard<'a, ExchangeState> {
    condition
        .wait_timeout(state, timeout)
        .unwrap_or_else(|error| error.into_inner())
        .0
}
/// Ends the exchange: queued work is dropped and both waits return.
fn cancel(exchange: &Exchange) {
    let mut state = exchange.lock();
    state.cancelled = true;
    state.to_create.clear();
    state.arrays.clear();
    exchange.wake.notify_all();
    exchange.stop.notify_all();
}
/// Pairs between background prewarm progress logs.
const LOG_INTERVAL: usize = 256;
/// Polling interval while waiting for enough graphics-state observations.
const LEARNED_STATE_RECHECK: Duration = Duration::from_secs(1);
/// Admits captured programs to compile workers and polls their creation on
/// the GPU thread without waiting for compilation.
pub(crate) struct StaticShaderPrewarmer {
    compiler: Arc<ComputeCompiler>,
    exchange: Arc<Exchange>,
    pending: Vec<Pending>,
    bounds: PrewarmBounds,
    writer: Option<StoreWriter>,
}
impl StaticShaderPrewarmer {
    /// One step; true when a program was admitted or ended.
    pub(crate) fn pump(&mut self) -> bool {
        let mut progressed = false;
        let mut outgoing = Vec::new();
        let to_writer = self.writer.is_some();
        let mut state = self.exchange.lock();
        let mut store = |state: &mut ExchangeState, finished| {
            if to_writer {
                outgoing.push(finished);
            } else {
                state.to_store.push_back(finished);
            }
        };
        let mut index = 0;
        while index < self.pending.len() {
            let status = self.pending[index].ticket.metadata_status();
            if matches!(status, ProgramStatus::Pending) {
                index += 1;
                continue;
            }
            let pending = self.pending.remove(index);
            state.in_flight -= 1;
            progressed = true;
            match status {
                ProgramStatus::Ready(program) => {
                    state.progress.prepared_programs += 1;
                    if let Some(record) = pending.ticket.take_prewarm_record() {
                        store(&mut state, Finished::Program(pending.id, record));
                    }
                    if needs_array_variant(&*program) && !pending.array && !state.cancelled {
                        state
                            .arrays
                            .push_back((pending.id, pending.program, pending.state));
                    }
                }
                ProgramStatus::Failed(error) | ProgramStatus::CaptureRequired(error) => {
                    state.fail(error.to_string());
                    store(&mut state, Finished::Failure(pending.id, error.to_string()));
                }
                ProgramStatus::Cancelled | ProgramStatus::Pending => {}
            }
        }
        while !state.cancelled
            && self.pending.len() < self.bounds.creating
            && let Some(captured) = state.to_create.pop_front()
        {
            drop(state);
            let admitted = self.compiler.admit_sources(captured.prepared);
            state = self.exchange.lock();
            match admitted {
                Ok(ticket) => self.pending.push(Pending {
                    id: captured.id,
                    program: captured.program,
                    array: captured.array,
                    state: captured.state,
                    ticket,
                }),
                Err(rejected)
                    if !matches!(
                        rejected.reason,
                        CompileRejectReason::InvalidInput | CompileRejectReason::Closed
                    ) =>
                {
                    state.to_create.push_front(Captured {
                        prepared: rejected
                            .prepared
                            .expect("capacity rejection retains sources"),
                        ..captured
                    });
                    break;
                }
                Err(rejected) if rejected.reason == CompileRejectReason::Closed => {
                    drop(state);
                    self.write(outgoing);
                    self.cancel();
                    return true;
                }
                Err(rejected) => {
                    state.in_flight -= 1;
                    let reason = format!("{:?}", rejected.reason);
                    state.fail(reason.clone());
                    store(&mut state, Finished::Failure(captured.id, reason));
                }
            }
            progressed = true;
        }
        self.exchange.wake.notify_all();
        drop(state);
        self.write(outgoing);
        progressed
    }
    /// The prepare pass's programs and failures, after the exchange's lock.
    fn write(&self, outgoing: Vec<Finished>) {
        if let Some(writer) = &self.writer {
            for finished in outgoing {
                writer.write(&self.exchange, finished);
            }
        }
    }
    /// Waits for the store writer to write what it was handed.
    pub(crate) fn finish_store(&mut self) -> std::io::Result<()> {
        if let Some(writer) = &mut self.writer {
            writer.finish()?;
        }
        self.exchange.lock().store_error.take().map_or(Ok(()), Err)
    }
    pub(crate) fn progress(&self) -> PrewarmProgress {
        self.exchange.lock().progress.clone()
    }
    pub(crate) fn skipped(&self) -> String {
        self.exchange.lock().skipped()
    }
    pub(crate) fn finished(&self) -> bool {
        self.exchange.lock().finished()
    }
    /// Ends the prewarm; programs still in creation are cancelled.
    pub(crate) fn cancel(&mut self) {
        cancel(&self.exchange);
        for pending in self.pending.drain(..) {
            self.compiler.cancel_speculative_program(&pending.ticket);
        }
    }
}
impl Drop for StaticShaderPrewarmer {
    fn drop(&mut self) {
        self.cancel();
        if let Err(error) = self.finish_store() {
            log::warn!(target: "Gpu", "Couldn't finish shader prewarm: {error}");
        }
    }
}
/// Whether the program asks for the size of a texture that a draw may bind as an array.
fn needs_array_variant(program: &impl spirv::CompiledShaderMetadata) -> bool {
    Stage::ALL.into_iter().any(|stage| {
        program.stage_metadata(stage).is_some_and(|metadata| {
            // A query that selects from the pools states its own shape.
            metadata.textures.iter().any(|texture| {
                texture.usage.texture_query && texture.key != TextureKey::POOL_INDEXED
            })
        })
    })
}
fn words(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks(8)
        .map(|bytes| {
            let mut word = [0; 8];
            word[..bytes.len()].copy_from_slice(bytes);
            u64::from_le_bytes(word)
        })
        .collect()
}
/// The translation parameters of the prepared programs, besides each program's code, state and
/// resources.
#[derive(Clone, Copy)]
enum Parameters {
    /// The emulated GPU's, on a device with these capabilities and binding policy.
    Emulated {
        host: HostCapabilities,
        bindings: BindingPolicy,
    },
    HostDriver(crate::HostDriverTranslation),
}
impl Parameters {
    /// The host capabilities, binding policy and compile options of a program whose first
    /// stage is `stage`, a graphics stage for any graphics program, and the resource capture
    /// its stages start from.
    fn translation_inputs(self, stage: Stage, array: bool) -> TranslationInputs {
        let resources = ResourceCapture::static_prewarm(array);
        match self {
            Self::Emulated { host, bindings } => TranslationInputs {
                host,
                bindings,
                options: CompileOptions {
                    analyze_vertex_inputs: true,
                    pool_handles: None,
                    buffers: jinnxd_shader::blocks::BufferForm::Descriptors,
                    address_translation: jinnxd_shader::AddressTranslation::Tables,
                    task_stage: jinnxd_shader::TaskStage::Native,
                },
                resources,
            },
            Self::HostDriver(translation) => TranslationInputs {
                host: translation.host,
                bindings: translation.bindings,
                options: translation.options(stage),
                resources: resources.with_constant_buffer_use(translation.selectable_banks),
            },
        }
    }
}
/// What a prepared program is translated with besides its code and state.
struct TranslationInputs {
    host: HostCapabilities,
    bindings: BindingPolicy,
    options: CompileOptions,
    /// The resource capture the program's stages start from.
    resources: ResourceCapture,
}
/// `program` as the host driver translates it with `translation`, in the state it starts with
/// (`host_driver_initial_state`), capturing `feedback`.
pub(crate) fn host_driver_source(
    program: &StaticProgram,
    translation: crate::HostDriverTranslation,
    feedback: TransformFeedback,
) -> Result<ProgramSource, Error> {
    let unaligned = translation.unaligned_storage_buffers;
    let state = crate::host_driver_initial_state();
    let parameters = Parameters::HostDriver(translation);
    source(program, state, parameters, false, unaligned, feedback)
}
fn source(
    program: &StaticProgram,
    mut state: GraphicsState,
    parameters: Parameters,
    array: bool,
    unaligned: bool,
    feedback: TransformFeedback,
) -> Result<ProgramSource, Error> {
    let stage = match program {
        StaticProgram::Graphics { .. } => Stage::Vertex,
        StaticProgram::Compute { .. } => Stage::Compute,
    };
    let TranslationInputs {
        host,
        bindings,
        options,
        resources,
    } = parameters.translation_inputs(stage, array);
    let resources = resources
        .with_unaligned_storage_buffers(unaligned)
        .with_transform_feedback(feedback);
    let capture = match program {
        StaticProgram::Graphics {
            isa,
            vertex_a,
            stages,
            tessellation,
            mesh,
            primitive_header,
        } => {
            state.early_z_force = false;
            state.tessellation =
                tessellation.map_or_else(Default::default, Tessellation::from_register);
            state.topology = state.tessellation.output_topology();
            state.fragment_output_types = [0; 8];
            state.attribute_types = [0; 32];
            state.mesh = *mesh;
            let captures = stages
                .iter()
                .map(|stage| match stage.stage {
                    Stage::Task => StageCapture::mesh(
                        *isa,
                        &words(&stage.code),
                        &stage.cb1,
                        state.clone(),
                        jinnxd_shader::MeshStage::Task,
                        resources.clone(),
                    ),
                    Stage::Mesh => StageCapture::mesh(
                        *isa,
                        &words(&stage.code),
                        &stage.cb1,
                        state.clone(),
                        jinnxd_shader::MeshStage::Mesh {
                            primitive_header: primitive_header.as_deref().copied(),
                        },
                        resources.clone(),
                    ),
                    _ => StageCapture::graphics(
                        *isa,
                        &words(&stage.code),
                        &stage.cb1,
                        state.clone(),
                        resources.clone(),
                    ),
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| Error::GuestShader(spirv::ShaderError::Capture(e)))?;
            let vertex_a = vertex_a
                .as_ref()
                .map(|stage| {
                    StageCapture::graphics(
                        *isa,
                        &words(&stage.code),
                        &stage.cb1,
                        state.clone(),
                        resources.clone(),
                    )
                })
                .transpose()
                .map_err(|e| Error::GuestShader(spirv::ShaderError::Capture(e)))?;
            CompilationInput::graphics(captures, vertex_a, host, bindings, options)
                .map_err(|e| Error::GuestShader(spirv::ShaderError::Capture(e)))?
        }
        StaticProgram::Compute {
            isa,
            stage,
            state: compute_state,
            packed_buffer_bytes,
        } => {
            let resources = match *packed_buffer_bytes {
                Some((start, end)) => resources.with_packed_buffer_records(start..end),
                None => resources,
            };
            let capture = StageCapture::compute(
                *isa,
                &words(&stage.code),
                &stage.cb1,
                *compute_state,
                resources,
            )
            .map_err(|e| Error::GuestShader(spirv::ShaderError::Capture(e)))?;
            CompilationInput::compute(capture, host, bindings, options)
                .map_err(|e| Error::GuestShader(spirv::ShaderError::Capture(e)))?
        }
    };
    ProgramSource::guest(capture)
}
/// Fallback graphics state when fewer than sixteen programs were observed.
pub(crate) fn default_prewarm_state() -> GraphicsState {
    GraphicsState {
        early_z_force: false,
        topology: InputTopology::Triangles,
        tessellation: Tessellation::default(),
        alpha_to_coverage: false,
        alpha_to_coverage_dither: false,
        viewport_transform_disabled: false,
        depth_mode: true,
        program_point_size: true,
        point_size_bits: 1f32.to_bits(),
        alpha_test: AlphaTest::Always,
        alpha_test_reference_bits: 0,
        attribute_types: [0; 32],
        constant_buffer_draw_parameters: true,
        indirect_draw_parameters: false,
        fragment_output_types: [0; 8],
        dual_source_blend: false,
        y_negate: false,
        origin_upper_left: true,
        halve_primitive_id: false,
        viewport_swizzle: 0,
        mesh: None,
    }
}

/// Observed programs required before selecting a representative graphics state.
const MINIMUM_OBSERVED_PROGRAMS: usize = 16;
type PrewarmSignature = (bool, bool, bool, AlphaTest, u32, bool, bool, bool);
/// Startup keeps vote counts and one representative state per signature instead
/// of retaining a graphics-state clone for every persisted capture.
#[derive(Default)]
pub(crate) struct PrewarmObservations {
    signatures: std::collections::HashMap<PrewarmSignature, (usize, GraphicsState)>,
    /// Programs translated with aligned and with unaligned storage buffers;
    /// a program without storage buffers votes for neither.
    unaligned_votes: [usize; 2],
    total: usize,
}
impl PrewarmObservations {
    fn observe(&mut self, state: GraphicsState, unaligned: Option<bool>) {
        let signature = (
            state.viewport_transform_disabled,
            state.alpha_to_coverage && state.alpha_to_coverage_dither,
            state.depth_mode,
            state.alpha_test,
            if state.alpha_test == AlphaTest::Always {
                0
            } else {
                state.alpha_test_reference_bits
            },
            state.constant_buffer_draw_parameters,
            state.dual_source_blend,
            state.y_negate,
        );
        let entry = self.signatures.entry(signature).or_insert((0usize, state));
        entry.0 += 1;
        if let Some(unaligned) = unaligned {
            self.unaligned_votes[usize::from(unaligned)] += 1;
        }
        self.total += 1;
    }
    /// The first stage's graphics state of a captured program and the storage
    /// buffer alignment it was translated with.
    pub(crate) fn observe_input(&mut self, input: &CompilationInput) {
        if let Some(stage) = input.stages().first()
            && let StageParameters::Graphics { state, .. } = stage.parameters()
        {
            self.observe(state.as_ref().clone(), input.unaligned_storage_buffers());
        }
    }
    /// After sixteen observations, a state with the most common prewarm
    /// signature and the alignment most programs with storage buffers use.
    pub(crate) fn learned(&self) -> Option<ProgramState> {
        if self.total < MINIMUM_OBSERVED_PROGRAMS {
            return None;
        }
        self.signatures
            .values()
            .max_by_key(|entry| entry.0)
            .map(|(_, state)| {
                let [aligned, unaligned] = self.unaligned_votes;
                (state.clone(), unaligned > aligned)
            })
    }
}
