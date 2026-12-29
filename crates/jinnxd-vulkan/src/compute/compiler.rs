mod background;
pub use background::BackgroundProgram;
mod program_queue;
pub(crate) use program_queue::ProgramQueue;
mod ready_cache;
use super::cache::{CachedProgram, TranslationStore};
use super::linked_program::ProgramRole;
use super::{ComputeShader, HostComputeSource, ProgramSource, native::NativeWorker};
use super::{GeneratingProgram, InlineProgram, PreparedGeneration, TranslatedProgram};
use crate::graphics::ShaderProgram;
use crate::{Device, Error, Result};
use ready_cache::ReadyCache;
use std::{
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
};

/// Complete failure identity retained for frontend readiness/live validation.
pub struct LiveFailureCandidate(Arc<FailedProgram>);
impl LiveFailureCandidate {
    pub fn input(&self) -> &jinnxd_shader::CompilationInput {
        &self.0.identity
    }
}
fn compatible_failure_code(
    old: &jinnxd_shader::CompilationInput,
    new: &jinnxd_shader::CompilationInput,
) -> bool {
    if old.stages().len() != new.stages().len()
        || old.vertex_a().is_some() != new.vertex_a().is_some()
    {
        return false;
    }
    old.stages()
        .iter()
        .zip(new.stages())
        .chain(old.vertex_a().zip(new.vertex_a()))
        .all(|(a, b)| {
            let n = a
                .discovery()
                .code_words()
                .len()
                .min(b.discovery().code_words().len());
            a.stage() == b.stage()
                && a.raw_graphics_header() == b.raw_graphics_header()
                && a.discovery().code_words()[..n] == b.discovery().code_words()[..n]
                && a.discovery().extra_code_words().all(|(offset, value)| {
                    b.discovery()
                        .captured_code_word(offset)
                        .is_none_or(|current| current == value)
                })
                && b.discovery().extra_code_words().all(|(offset, value)| {
                    a.discovery()
                        .captured_code_word(offset)
                        .is_none_or(|current| current == value)
                })
        })
}

/// Nonzero compilation admission limits, reducible from the defaults.
/// Workers may range from one to eight. Completed artifacts do not consume
/// admission capacity and remain cached until their game ends or the compiler
/// shuts down, unless retention limits are explicitly configured.
/// Driver memory, shader binary bytes and translation temporaries are not measured.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct CompileLimits {
    pub workers: usize,
    pub max_queued: usize,
    pub max_jobs: usize,
    pub max_input_bytes: usize,
    /// Largest emitted SPIR-V of one program, unlimited by default.
    pub max_spirv_bytes: usize,
    /// Total stage units in queued and running jobs, including cancelled workers.
    pub max_pending_shaders: usize,
    /// Optional ready-cache stage limit. None retains every completed artifact.
    pub max_cached_shaders: Option<usize>,
    /// Optional ready-cache key budget, independent of pending input bytes.
    pub max_cached_key_bytes: Option<usize>,
    /// Failure records have their own budget, independent of ready artifacts.
    pub max_failure_key_bytes: usize,
}
// Hosts run one worker per thread within the base range; larger hosts give
// workers the threads left after reserving guest CPU cores and the GPU and
// render threads.
const RESERVED_HOST_THREADS: usize = 6;
const MIN_COMPILE_WORKERS: usize = 2;
const BASE_COMPILE_WORKERS: usize = 4;
const MAX_COMPILE_WORKERS: usize = 8;
fn default_compile_workers(host_threads: usize) -> usize {
    let base = host_threads.clamp(MIN_COMPILE_WORKERS, BASE_COMPILE_WORKERS);
    host_threads
        .saturating_sub(RESERVED_HOST_THREADS)
        .clamp(base, MAX_COMPILE_WORKERS)
}
impl Default for CompileLimits {
    fn default() -> Self {
        Self {
            workers: thread::available_parallelism()
                .map_or(MIN_COMPILE_WORKERS, |n| default_compile_workers(n.get())),
            max_queued: 16,
            max_jobs: 32,
            max_input_bytes: 64 * 1024 * 1024,
            max_spirv_bytes: usize::MAX,
            max_pending_shaders: 64,
            max_cached_shaders: None,
            max_cached_key_bytes: None,
            max_failure_key_bytes: 64 * 1024 * 1024,
        }
    }
}
impl CompileLimits {
    fn valid(self) -> bool {
        let defaults = Self::default();
        [
            (self.workers, MAX_COMPILE_WORKERS),
            (self.max_queued, defaults.max_queued),
            (self.max_jobs, defaults.max_jobs),
            (self.max_input_bytes, defaults.max_input_bytes),
            (self.max_spirv_bytes, defaults.max_spirv_bytes),
            (self.max_pending_shaders, defaults.max_pending_shaders),
            (self.max_failure_key_bytes, defaults.max_failure_key_bytes),
        ]
        .into_iter()
        .all(|(n, maximum)| n != 0 && n <= maximum)
            && self.max_cached_shaders != Some(0)
            && self.max_cached_key_bytes != Some(0)
    }
}
/// Demand precedes speculation; each class keeps admission order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Priority {
    Demand,
    Speculative,
    /// Created by the thread that admits it, never by the compiler's workers, so that a demand
    /// always finds them free ([`ComputeCompiler::admit_background`]).
    Background,
}
/// The priority of a job. A demand can raise it and its owner can withdraw it while the job runs,
/// and the worker reads both again while it waits for a large compile's turn, so the entry and the
/// worker share it.
#[derive(Debug)]
pub(super) struct JobPriority {
    admitted: Priority,
    demanded: AtomicBool,
    withdrawn: AtomicBool,
}
impl JobPriority {
    pub(super) fn new(admitted: Priority) -> Arc<Self> {
        Arc::new(Self {
            admitted,
            demanded: AtomicBool::new(admitted == Priority::Demand),
            withdrawn: AtomicBool::new(false),
        })
    }
    fn get(&self) -> Priority {
        if self.demanded() {
            Priority::Demand
        } else {
            self.admitted
        }
    }
    pub(super) fn demanded(&self) -> bool {
        self.demanded.load(Ordering::Acquire)
    }
    fn demand(&self, large_compiles: &super::native::LargeCompiles) {
        self.demanded.store(true, Ordering::Release);
        large_compiles.priority_changed();
    }
    /// Whether no frame can ask for the job.
    pub(super) fn withdrawn(&self) -> bool {
        self.withdrawn.load(Ordering::Acquire)
    }
    pub(super) fn withdraw(&self, large_compiles: &super::native::LargeCompiles) {
        self.withdrawn.store(true, Ordering::Release);
        large_compiles.priority_changed();
    }
}
#[derive(Clone, Debug)]
pub enum ShaderStatus {
    Pending,
    Ready(Arc<ComputeShader>),
    Failed(Arc<Error>),
    Cancelled,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompileRejectReason {
    Closed,
    InvalidInput,
    QueueFull,
    JobsFull,
    InputBytesFull,
    ShadersFull,
}
#[derive(Debug)]
pub struct CompileRejected {
    pub reason: CompileRejectReason,
    pub source: HostComputeSource,
}

/// Final worker-discovered guest access metadata. Availability is independent
/// of native readiness and never reports a GPU execution/completion event.
#[derive(Clone, Debug)]
pub struct ProgramPreparationInfo {
    stages: Vec<(jinnxd_shader::Stage, jinnxd_shader::spirv::ShaderMetadata)>,
    pub local_size: Option<[u32; 3]>,
}
impl ProgramPreparationInfo {
    pub(super) fn new(
        stages: Vec<(jinnxd_shader::Stage, jinnxd_shader::spirv::ShaderMetadata)>,
        local_size: Option<[u32; 3]>,
    ) -> Self {
        Self { stages, local_size }
    }
    pub fn stages(&self) -> &[(jinnxd_shader::Stage, jinnxd_shader::spirv::ShaderMetadata)] {
        &self.stages
    }
    pub fn stage_metadata(
        &self,
        stage: jinnxd_shader::Stage,
    ) -> Option<&jinnxd_shader::spirv::ShaderMetadata> {
        self.stages
            .iter()
            .find_map(|(kind, metadata)| (*kind == stage).then_some(metadata))
    }
    fn from_program(program: &crate::graphics::ProgramMetadata) -> Self {
        use jinnxd_shader::{Stage, spirv::CompiledShaderMetadata};
        let stages = Stage::ALL
            .into_iter()
            .filter_map(|stage| {
                program
                    .stage_metadata(stage)
                    .map(|metadata| (stage, metadata.clone()))
            })
            .collect();
        Self {
            stages,
            local_size: program.local_size(),
        }
    }
}
#[derive(Clone, Debug)]
pub enum ProgramStatus<P = Arc<ShaderProgram>> {
    Pending,
    CaptureRequired(Arc<Error>),
    Ready(P),
    Failed(Arc<Error>),
    Cancelled,
}
/// Whether a translation failed because its capture lacks guest words. A
/// background translation reports this instead of a program failure: the
/// program is translated inline when a draw or dispatch needs it.
fn needs_capture(error: &Error) -> bool {
    use jinnxd_shader::{CaptureError, DiscoveryError, ResourceError, spirv::ShaderError};
    matches!(
        error,
        Error::GuestShader(
            ShaderError::Discovery(
                DiscoveryError::RequiredCodeRanges(_)
                    | DiscoveryError::RequiredCodeWord { .. }
                    | DiscoveryError::RequiredCb1Word { .. }
            ) | ShaderError::Capture(
                CaptureError::RequiredTextureWords(_)
                    | CaptureError::RequiredTextureDescriptor { .. }
                    | CaptureError::RequiredTextureWord { .. }
            ) | ShaderError::Resource(ResourceError::Capture(
                CaptureError::RequiredTextureDescriptor { .. }
                    | CaptureError::RequiredTextureWord { .. }
            ))
        )
    )
}
#[derive(Debug)]
pub struct ProgramCompileRejected {
    pub reason: CompileRejectReason,
    pub source: ProgramSource,
}
impl std::fmt::Display for ProgramCompileRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "program compile request rejected: {:?}", self.reason)
    }
}
impl std::error::Error for ProgramCompileRejected {}
/// Owned snapshot translation, handed back to the GPU producer before it
/// creates the renderer program. Contains no Vulkan object or renderer owner.
pub struct SourcesPrepared {
    source: ProgramSource,
    plan: super::program_plan::ProgramPlan,
    retention: Retention,
}
impl SourcesPrepared {
    pub fn source(&self) -> &ProgramSource {
        &self.source
    }
}
pub struct SourcesRejected {
    pub reason: CompileRejectReason,
    pub prepared: Option<SourcesPrepared>,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum AdmissionMode {
    Lookup,
    /// Inline work whose guest programs the render thread creates when it binds them.
    Inline,
    /// Inline work whose programs the workers create, for a caller that records its own
    /// commands and never binds programs on the render thread.
    InlineOnWorkers,
    Queued,
}
/// How a request is admitted.
enum Admission {
    Valid,
    /// A caller error, such as a capture for another host: rejected.
    Invalid,
    /// A guest program this host cannot build. It fails like a program whose
    /// translation failed: the caller skips its draws or dispatches. With
    /// `record`, the failure depends only on state the failure identity
    /// keeps, so it is recorded like a worker failure.
    Fails {
        error: Error,
        record: bool,
    },
}
/// Formats a compilation failure with its error category.
fn program_failure_message(error: &Error) -> String {
    let category = match error {
        Error::Unsupported(_) => "Unsupported",
        Error::Vulkan(_) => return error.to_string(),
        Error::Message(_) => "Message",
        Error::HeadlessDeviceMissing(_) => "HeadlessDeviceMissing",
        Error::HeadlessDeviceAmbiguous(_) => "HeadlessDeviceAmbiguous",
        Error::InvalidComputeLimits => "InvalidComputeLimits",
        Error::InvalidComputeInput(_) => "InvalidComputeInput",
        Error::GuestShader(_) => "GuestShader",
        Error::CompilePanicked => "CompilePanicked",
        Error::Worker(_) => "Worker",
        Error::FrameEvents(_) => "FrameEvents",
        Error::DeviceLimit(_) => "DeviceLimit",
        Error::ShaderLimit { .. } => "ShaderLimit",
        Error::GalResourceRendererMismatch => "GalResourceRendererMismatch",
        Error::DedicatedAllocationRequired => "DedicatedAllocationRequired",
        Error::Texture(_) => "Texture",
        Error::MissingDeviceFeature(_) => "MissingDeviceFeature",
        Error::Udmabuf(_) => "Udmabuf",
        Error::GuestPages(_) => "GuestPages",
        Error::MappedMemoryShortfall(_) => "MappedMemoryShortfall",
        Error::Stopped => "Stopped",
        Error::Session(_) => "Session",
        Error::Shared(inner) => return program_failure_message(inner),
    };
    format!("{category}: {error}")
}
fn log_program_failure(error: &Error) {
    log::error!(target: "Gpu", "Shader compilation failed: {}", program_failure_message(error));
}
#[derive(PartialEq, Eq)]
enum WorkSource {
    Compute(HostComputeSource),
    Program(ProgramSource),
}
impl WorkSource {
    fn shader_count(&self) -> usize {
        match self {
            Self::Compute(_) => 1,
            Self::Program(p) => p.stage_count(),
        }
    }
    fn input_bytes(&self) -> Option<usize> {
        match self {
            Self::Compute(c) => c.input_bytes(),
            Self::Program(p) => p.input_bytes(),
        }
    }
    fn is_static_prewarm(&self) -> bool {
        matches!(self, Self::Program(p) if p.is_static_prewarm())
    }
}

#[derive(Clone, Debug)]
pub(super) enum Artifact {
    Native(Arc<ComputeShader>),
    Program(Arc<ProgramArtifact>),
}
#[derive(Debug)]
pub(super) struct ProgramArtifact {
    native: std::result::Result<Arc<ShaderProgram>, Arc<Error>>,
    // Request jobs share the cached artifact, so linked handles retain one identity.
    linked: Arc<super::LinkedProgram>,
    /// An inline translation's record until the GPU thread transfers it to
    /// the disk cache writer.
    save: Mutex<Option<super::native::ProgramSave>>,
    /// A static prewarm program's record until the prewarm takes it for its
    /// store.
    prewarm: Mutex<Option<super::cache::PrewarmRecord>>,
}
#[derive(Clone, Debug)]
pub(super) enum Outcome {
    Pending,
    CaptureRequired(Arc<Error>),
    Ready(Artifact),
    Failed(Arc<Error>),
    Cancelled,
}
#[derive(Debug)]
struct Job {
    status: Mutex<Outcome>,
    publication: SourcePublication,
    /// The program's handles, published with its preparation info before
    /// native creation completes.
    linked: OnceLock<Arc<super::LinkedProgram>>,
    done: Condvar,
}
#[derive(Default)]
struct Publication {
    preparation: Option<Arc<ProgramPreparationInfo>>,
    generated: Option<Generated>,
}
impl std::fmt::Debug for Publication {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Publication")
            .field("preparation", &self.preparation)
            .finish_non_exhaustive()
    }
}
#[derive(Debug)]
pub(crate) enum SourceState {
    Ready,
    Faulted,
    Retired,
}
#[derive(Debug, Default)]
pub(crate) struct SourceCompletion {
    state: OnceLock<SourceState>,
    signal: OnceLock<SourceWait>,
    publication: Mutex<Publication>,
}
#[derive(Debug, Default)]
struct SourceWait {
    wait: Mutex<()>,
    changed: Condvar,
}
impl SourceCompletion {
    pub(super) fn with_preparation(preparation: &ProgramPreparationInfo) -> Self {
        Self {
            publication: Mutex::new(Publication {
                preparation: Some(Arc::new(preparation.clone())),
                generated: None,
            }),
            ..Default::default()
        }
    }
    pub(crate) fn get(&self) -> Option<&SourceState> {
        self.state.get()
    }
    fn notify(&self) {
        if let Some(signal) = self.signal.get() {
            let _wait = signal.wait.lock().unwrap();
            signal.changed.notify_one();
        }
    }
    fn publish(&self, state: SourceState) -> std::result::Result<(), SourceState> {
        let result = self.state.set(state);
        if result.is_ok() {
            self.notify();
        }
        result
    }
    fn retire(&self) {
        if self.state.get().is_none() && self.state.set(SourceState::Retired).is_ok() {
            self.notify();
        }
    }
    pub(crate) fn wait_for(&self, duration: std::time::Duration) {
        if self.state.get().is_some() {
            return;
        }
        let signal = self.signal.get_or_init(SourceWait::default);
        let wait = signal.wait.lock().unwrap();
        if self.state.get().is_none() {
            drop(signal.changed.wait_timeout(wait, duration).unwrap());
        }
    }
}
#[expect(
    clippy::large_enum_variant,
    reason = "local publication owns its completion state while shared publication retains an Arc"
)]
enum SourcePublication {
    Local {
        state: OnceLock<SourceState>,
        publication: Mutex<Publication>,
    },
    Shared(Arc<SourceCompletion>),
}
impl std::fmt::Debug for SourcePublication {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SourcePublication")
            .field(&self.get())
            .finish()
    }
}
impl SourcePublication {
    fn lock(&self) -> std::sync::LockResult<std::sync::MutexGuard<'_, Publication>> {
        match self {
            Self::Local { publication, .. } => publication.lock(),
            Self::Shared(source) => source.publication.lock(),
        }
    }
    fn shared(&self) -> &Arc<SourceCompletion> {
        let Self::Shared(source) = self else {
            unreachable!("renderer source mailbox")
        };
        source
    }
    fn get(&self) -> Option<&SourceState> {
        match self {
            Self::Local { state, .. } => state.get(),
            Self::Shared(source) => source.get(),
        }
    }
    fn set(&self, value: SourceState) -> std::result::Result<(), SourceState> {
        match self {
            Self::Local { state, .. } => state.set(value),
            Self::Shared(source) => source.publish(value),
        }
    }
    fn retire(&self) {
        match self {
            Self::Local { state, .. } => {
                state.get_or_init(|| SourceState::Retired);
            }
            Self::Shared(source) => source.retire(),
        }
    }
}
/// Stable compile identity and CPU-only source projection. Queue retention never
/// retains a Job, linked handle or native resource owner.
#[derive(Debug)]
pub(crate) struct ProgramCompilation {
    sources: Arc<SourceCompletion>,
    role: ProgramRole,
    admitted: OnceLock<()>,
    complete: OnceLock<()>,
}
impl ProgramCompilation {
    pub(crate) fn is_complete(&self) -> bool {
        self.complete.get().is_some()
    }
    pub(crate) fn complete(&self) {
        self.complete
            .set(())
            .expect("single native task completion");
    }
    pub(crate) fn admit_native(&self) {
        self.admitted.set(()).expect("single native admission");
    }
    pub(crate) fn native_admitted(&self) -> bool {
        self.admitted.get().is_some()
    }
}
impl Job {
    fn wait(&self) {
        drop(
            self.done
                .wait_while(self.status.lock().unwrap(), |status| {
                    matches!(status, Outcome::Pending)
                })
                .unwrap(),
        );
    }
    fn new(status: Outcome) -> Arc<Self> {
        let (preparation, linked) = match &status {
            Outcome::Ready(Artifact::Program(program)) => (
                Some(Arc::new(ProgramPreparationInfo::from_program(
                    program.linked.metadata(),
                ))),
                Some(program.linked.clone()),
            ),
            _ => (None, None),
        };
        Self::create(status, preparation, linked, false)
    }
    fn with_preparation(
        status: Outcome,
        preparation: Option<Arc<ProgramPreparationInfo>>,
    ) -> Arc<Self> {
        Self::create(status, preparation, None, false)
    }
    fn create(
        status: Outcome,
        preparation: Option<Arc<ProgramPreparationInfo>>,
        linked: Option<Arc<super::LinkedProgram>>,
        render: bool,
    ) -> Arc<Self> {
        let pending = matches!(status, Outcome::Pending);
        let publication = match linked
            .as_ref()
            .filter(|_| pending)
            .and_then(|linked| linked.program().source_completion())
        {
            Some(source) => SourcePublication::Shared(source.clone()),
            None if render => SourcePublication::Shared(Arc::new(SourceCompletion {
                publication: Mutex::new(Publication {
                    preparation,
                    generated: None,
                }),
                ..Default::default()
            })),
            None => SourcePublication::Local {
                state: OnceLock::new(),
                publication: Mutex::new(Publication {
                    preparation,
                    generated: None,
                }),
            },
        };
        Arc::new(Self {
            status: Mutex::new(status),
            publication,
            linked: linked.map_or_else(OnceLock::new, OnceLock::from),
            done: Condvar::new(),
        })
    }
    /// Publish the planned program; `false` when another plan was published
    /// first.
    fn publish(
        &self,
        linked: Arc<super::LinkedProgram>,
        preparation: ProgramPreparationInfo,
    ) -> bool {
        if self.linked.set(linked).is_err() {
            return false;
        }
        self.publication.lock().unwrap().preparation = Some(Arc::new(preparation));
        true
    }
}
/// What the GPU frontend binds for a program ticket.
pub enum ProgramSelection {
    /// The program's handles and metadata; its native creation may still run.
    Linked(Arc<super::LinkedProgram>),
    Failed(Arc<Error>),
    Cancelled,
}
/// Clones join one result; dropping a ticket does not cancel shared work.
#[derive(Clone, Debug)]
pub struct CompileTicket(Arc<Job>);
impl CompileTicket {
    /// The shader once its creation ends, for a thread that a frame waits on.
    pub(crate) fn wait_shader(&self) -> ShaderStatus {
        if matches!(self.poll(), ShaderStatus::Pending) {
            let _wait = crate::ShaderWait::start();
            self.0.wait();
        }
        self.poll()
    }
    pub fn poll(&self) -> ShaderStatus {
        match &*self.0.status.lock().unwrap() {
            Outcome::Pending => ShaderStatus::Pending,
            Outcome::Ready(Artifact::Native(p)) => ShaderStatus::Ready(p.clone()),
            Outcome::Ready(Artifact::Program(_)) => {
                unreachable!("compute ticket owns compute work")
            }
            Outcome::Failed(e) => ShaderStatus::Failed(e.clone()),
            Outcome::Cancelled => ShaderStatus::Cancelled,
            Outcome::CaptureRequired(_) => ShaderStatus::Failed(Arc::new(
                Error::InvalidComputeInput("buffer adapter needs additional guest capture"),
            )),
        }
    }
}

/// Clones join the same preparation; dropping tickets does not cancel work.
#[derive(Clone, Debug)]
pub struct ProgramCompileTicket(Arc<Job>);
impl ProgramCompileTicket {
    pub(crate) fn wait(&self) -> ProgramStatus {
        self.0.wait();
        self.poll()
    }
    pub fn prepared_metadata(&self) -> Option<Arc<ProgramPreparationInfo>> {
        self.0.publication.lock().unwrap().preparation.clone()
    }
    /// The program's handles and metadata once it is planned, also when its
    /// native creation then fails. `None` for a rejected translation.
    pub fn planned_program(&self) -> Option<Arc<super::LinkedProgram>> {
        self.0.linked.get().cloned()
    }
    /// The program to bind. Never waits: a frontend holds an unfinished
    /// ticket only once its plan is published.
    pub(crate) fn select(&self) -> ProgramSelection {
        let job = &self.0;
        match &*job.status.lock().unwrap() {
            Outcome::Pending => ProgramSelection::Linked(
                job.linked
                    .get()
                    .expect("a frontend holds an unfinished ticket once it is planned")
                    .clone(),
            ),
            Outcome::CaptureRequired(_) => {
                unreachable!("a planned program does not need more guest capture")
            }
            Outcome::Ready(Artifact::Program(program)) => {
                ProgramSelection::Linked(program.linked.clone())
            }
            Outcome::Failed(error) => ProgramSelection::Failed(error.clone()),
            Outcome::Cancelled => ProgramSelection::Cancelled,
            Outcome::Ready(_) => unreachable!("program ticket owns program work"),
        }
    }
    /// Returns false while native creation runs. Once it is created, an
    /// inline translation's record goes to the disk cache writer; a program
    /// that failed, or was not translated inline, saves nothing.
    pub fn try_save(&self) -> bool {
        match &*self.0.status.lock().unwrap() {
            Outcome::Pending => false,
            Outcome::Ready(Artifact::Program(program)) => {
                if let Some(save) = program.save.lock().unwrap().take() {
                    save.write();
                }
                true
            }
            _ => true,
        }
    }
    pub fn metadata_status(&self) -> ProgramStatus<Arc<crate::graphics::ProgramMetadata>> {
        self.map_status(|program| program.linked.metadata().clone())
    }
    /// `metadata_status` once the program's creation ends.
    pub fn wait_metadata(&self) -> ProgramStatus<Arc<crate::graphics::ProgramMetadata>> {
        self.0.wait();
        self.metadata_status()
    }
    /// The record of the static prewarm program this creation translated,
    /// taken once for the prewarm store.
    pub fn take_prewarm_record(&self) -> Option<super::cache::PrewarmRecord> {
        match &*self.0.status.lock().unwrap() {
            Outcome::Ready(Artifact::Program(program)) => program.prewarm.lock().unwrap().take(),
            _ => None,
        }
    }
    pub fn poll(&self) -> ProgramStatus {
        self.map_status(|program| program.native.as_ref().expect("successful program").clone())
    }
    fn map_status<P>(&self, ready: impl FnOnce(&ProgramArtifact) -> P) -> ProgramStatus<P> {
        match &*self.0.status.lock().unwrap() {
            Outcome::Pending => ProgramStatus::Pending,
            Outcome::CaptureRequired(requirement) => {
                ProgramStatus::CaptureRequired(requirement.clone())
            }
            Outcome::Ready(Artifact::Program(program)) => match &program.native {
                Ok(_) => ProgramStatus::Ready(ready(program)),
                Err(error) => ProgramStatus::Failed(error.clone()),
            },
            Outcome::Failed(error) => ProgramStatus::Failed(error.clone()),
            Outcome::Cancelled => ProgramStatus::Cancelled,
            Outcome::Ready(_) => unreachable!("program ticket owns program work"),
        }
    }
}

/// An admitted inline translation: its ticket, and whether its program is
/// saved to the disk cache once created.
pub struct AdmittedProgram {
    pub ticket: ProgramCompileTicket,
    pub saves: bool,
}
pub enum ProgramLookup {
    Ready(ProgramCompileTicket),
    Joined(ProgramCompileTicket),
    Failed(ProgramCompileTicket),
    Miss(ProgramSource),
}
// This format revision is part of every key. Device identity and immutable enabled
// capabilities namespace the entire State: it is never shared between compilers.
const FORMAT_REVISION: u32 = 1;
#[derive(PartialEq, Eq)]
struct Key {
    source: WorkSource,
    revision: u32,
    cache: Option<super::ShaderCacheHandle>,
}
impl Key {
    /// A request for this pending work waits for it: the same key, or a
    /// guest program whose capture matches this one's canonical capture.
    fn joined_by(&self, request: &Key) -> bool {
        *self == *request
            || self.revision == request.revision
                && self.cache == request.cache
                && matches!((&self.source, &request.source),
                    (WorkSource::Program(pending), WorkSource::Program(request))
                        if pending.joined_by(request))
    }
}
/// Whether a created program joins the program table.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Retention {
    Table,
    /// Static prewarm programs that do not enter the ready cache, and programs
    /// of a game that ended while they were made.
    Dropped,
}
struct Entry {
    key: Arc<Key>,
    job: JobOwner,
    priority: Arc<JobPriority>,
    retention: Retention,
    /// The translation to save once the program is created, for a background program a draw
    /// uses.
    save: Option<TranslationSave>,
    running: bool,
    /// The background programs that share the entry. Once none is left it is withdrawn, unless a
    /// draw asked for it or the entry was admitted for other work.
    background_programs: usize,
    /// Lifts the caller's thread that runs the entry, for a demand that joins it; none while no
    /// such thread does.
    lift: Option<LiftThread>,
    bytes: usize,
    planned: Option<Planned>,
    render: bool,
    host_compute: Option<super::native::PreparedHostCompute>,
    parts: Vec<RenderPart>,
}
/// Makes a thread run as those a frame waits on do.
pub type LiftThread = Arc<dyn Fn() + Send + Sync>;
/// The translation of a background program that a draw uses, which a worker saves to the disk
/// cache of its source.
struct TranslationSave {
    source: ProgramSource,
    translated: super::translated::HeldTranslation,
}
enum JobOwner {
    Pending(Arc<Job>),
    Renderer {
        receiver: std::sync::Weak<Job>,
        cached: Option<Arc<super::LinkedProgram>>,
    },
    Published,
    Cancelled,
}
impl JobOwner {
    fn pending(&self) -> Option<&Arc<Job>> {
        match self {
            Self::Pending(job) => Some(job),
            Self::Renderer { .. } | Self::Published | Self::Cancelled => None,
        }
    }
    fn receiver(&self) -> Option<Arc<Job>> {
        match self {
            Self::Pending(job) => Some(job.clone()),
            Self::Renderer { receiver, .. } => receiver.upgrade(),
            Self::Published | Self::Cancelled => None,
        }
    }
    fn join(&mut self) -> Option<Arc<Job>> {
        match self {
            Self::Renderer { receiver, cached } => {
                if let Some(job) = receiver.upgrade() {
                    return Some(job);
                }
                let linked = cached.as_ref()?.clone();
                let sources = linked.program().compilation().sources.clone();
                let job = Arc::new(Job {
                    status: Mutex::new(Outcome::Pending),
                    publication: SourcePublication::Shared(sources),
                    linked: OnceLock::from(linked),
                    done: Condvar::new(),
                });
                *receiver = Arc::downgrade(&job);
                Some(job)
            }
            Self::Pending(job) => Some(job.clone()),
            Self::Published | Self::Cancelled => None,
        }
    }
    fn cached(&self) -> Option<&Arc<super::LinkedProgram>> {
        match self {
            Self::Renderer { cached, .. } => cached.as_ref(),
            _ => None,
        }
    }
    fn matches(&self, job: &Arc<Job>) -> bool {
        match self {
            Self::Pending(pending) => Arc::ptr_eq(pending, job),
            Self::Renderer { receiver, .. } => std::ptr::eq(receiver.as_ptr(), Arc::as_ptr(job)),
            Self::Published | Self::Cancelled => false,
        }
    }
    fn cancelled(&self) -> bool {
        matches!(self, Self::Cancelled)
    }
}
impl Entry {
    /// Puts the entry ahead of other work for a frame that waits for it: wakes a worker for a
    /// queued one, and lifts the thread that runs one on a background core.
    fn demand(&self, shared: &Shared) {
        self.priority.demand(&shared.large_compiles);
        if let Some(lift) = &self.lift {
            lift();
        }
        if self.queued() {
            shared.available.notify_one();
        }
    }
    /// Takes the queued work of this entry for a worker to run.
    fn start(&mut self) -> NextWork {
        if let Some(part) = self
            .parts
            .iter_mut()
            .find(|part| matches!(part.phase, PartPhase::Queued(_)))
        {
            let PartPhase::Queued(native) = std::mem::replace(&mut part.phase, PartPhase::Running)
            else {
                unreachable!()
            };
            return NextWork::Part(self.key.clone(), part.role, native);
        }
        self.running = true;
        NextWork::Job(
            self.key.clone(),
            self.job.pending().expect("standalone pending job").clone(),
            self.planned.take(),
            self.retention,
            self.render,
            self.host_compute.take(),
        )
    }
    fn queued(&self) -> bool {
        (!self.render && !self.running)
            || self
                .parts
                .iter()
                .any(|part| matches!(part.phase, PartPhase::Queued(_)))
    }
    fn discard_unstarted(&mut self, retired: &mut Vec<PartPhase>) {
        for part in &mut self.parts {
            if matches!(part.phase, PartPhase::Awaiting(_) | PartPhase::Queued(_)) {
                retired.push(std::mem::replace(&mut part.phase, PartPhase::Finished));
            }
        }
    }
    fn active(&self) -> bool {
        self.running
            || self
                .parts
                .iter()
                .any(|part| matches!(part.phase, PartPhase::Preparing | PartPhase::Running))
    }
}
struct RenderPart {
    role: ProgramRole,
    compilation: Arc<ProgramCompilation>,
    phase: PartPhase,
}
#[expect(
    clippy::large_enum_variant,
    reason = "the queued phase owns the native part until a worker consumes it"
)]
enum PartPhase {
    Awaiting(crate::gal::ProgramCreation),
    Preparing,
    Queued(NativePart),
    Running,
    Finished,
}
struct NativePart {
    native: super::native::NativeProgram,
    translated: Option<Arc<TranslatedProgram>>,
    creation: crate::gal::ProgramCreation,
}
/// An inline translation, planned and published at admission. Its worker
/// creates the native program and prepares the translation record, which the
/// GPU thread hands to the disk cache writer (`ProgramCompileTicket::try_save`).
struct Planned {
    /// The admitted source with the query journal its plan recorded.
    source: ProgramSource,
    phase: ProgramPhase,
    linked: Arc<super::LinkedProgram>,
    creations: super::linked_program::ProgramCreations,
}
#[expect(
    clippy::large_enum_variant,
    reason = "the phase owns either the source plan or the native program and its preparation metadata"
)]
enum ProgramPhase {
    Sources {
        plan: super::program_plan::ProgramPlan,
        emission: Emission,
    },
    Native {
        native: super::native::NativeProgram,
        translated: Option<Arc<TranslatedProgram>>,
        preparation: ProgramPreparationInfo,
    },
}
impl Planned {
    fn preparation(&self) -> &ProgramPreparationInfo {
        match &self.phase {
            ProgramPhase::Sources { plan, .. } => plan.preparation(),
            ProgramPhase::Native { preparation, .. } => preparation,
        }
    }
}

#[expect(
    clippy::large_enum_variant,
    reason = "generation consumes the prepared shader while ready emission retains translated code"
)]
enum Emission {
    Ready(Option<Arc<TranslatedProgram>>),
    Generate {
        prepared: PreparedGeneration,
        saves: bool,
    },
}
struct Cached {
    key: Arc<Key>,
    artifact: Artifact,
    bytes: usize,
}
impl Cached {
    fn matches_with<E>(
        &self,
        key: &Key,
        code_matched: bool,
        queries: &[&dyn jinnxd_shader::StageInputQueries<AccessError = E>],
    ) -> bool {
        if self.key.revision != key.revision || self.key.cache != key.cache {
            return false;
        }
        match (&self.key.source, &key.source, &self.artifact) {
            (WorkSource::Program(old), WorkSource::Program(new), Artifact::Program(program))
                if code_matched =>
            {
                old.matches_prepared_specialization_with(new, program.linked.metadata(), queries)
            }
            _ => *self.key == *key,
        }
    }
}
/// A guest program whose translation or native creation failed. Requests
/// matching the retained canonical capture fail without a worker run. The
/// failure record byte limit evicts the least recently used records first.
struct FailedProgram {
    identity: jinnxd_shader::CompilationInput,
    revision: u32,
    cache: Option<super::ShaderCacheHandle>,
    error: Arc<Error>,
    /// Guest access metadata when the failure followed translation.
    preparation: Option<Arc<ProgramPreparationInfo>>,
    bytes: usize,
}
impl FailedProgram {
    fn matches(&self, key: &Key) -> bool {
        let WorkSource::Program(source) = &key.source else {
            return false;
        };
        self.revision == key.revision
            && self.cache == key.cache
            && source
                .captured_input()
                .is_some_and(|input| self.identity.matches_canonical(input))
    }
}
struct State {
    closed: bool,
    entries: Vec<Entry>,
    input_bytes: usize,
    cache: ReadyCache,
    /// Translations of created programs, saved after demanded work and before other work.
    saves: std::collections::VecDeque<TranslationSave>,
    failures: Vec<Arc<FailedProgram>>,
    failure_bytes: usize,
    /// Messages of unrecorded failures already logged, oldest first.
    reported: Vec<String>,
    render_queue: Option<RenderQueue>,
}
struct RenderQueue {
    incoming: Arc<Mutex<std::collections::VecDeque<Arc<ProgramCompilation>>>>,
    commands: crate::gal::ProgramCommandSender,
}
pub(crate) struct ProgramRequest(ProgramRequestKind);
enum ProgramRequestKind {
    Pending,
    Ready(Arc<ProgramCompilation>),
}
enum CreationCommands {
    Ready(smallvec::SmallVec<[Arc<ProgramCompilation>; 3]>),
    Pending,
}
struct Generated {
    source: WorkSource,
    result: std::result::Result<ReadySources, Arc<Error>>,
}
struct ReadySources {
    plan: super::program_plan::ProgramPlan,
    translated: Option<Arc<TranslatedProgram>>,
}
#[expect(
    clippy::large_enum_variant,
    reason = "backend preparation owns the compute input or the complete program plan"
)]
enum BackendPrepared {
    Compute(super::native::PreparedHostCompute),
    Program(Planned),
}
enum Compilation {
    Ready(Artifact),
    Adopted,
    Sources(Planned),
    Native(Planned),
}
impl State {
    /// Keeps `cached` for later requests within `limits`, and returns the programs it displaces
    /// for the caller to drop without the state lock.
    fn retain(&mut self, cached: Cached, limits: CompileLimits) -> Vec<Cached> {
        let max_shaders = limits.max_cached_shaders.unwrap_or(usize::MAX);
        let max_bytes = limits.max_cached_key_bytes.unwrap_or(usize::MAX);
        let shaders = cached.key.source.shader_count();
        let mut evicted = Vec::new();
        if cached.bytes > max_bytes || shaders > max_shaders {
            return evicted;
        }
        while self.cache.shaders > max_shaders - shaders
            || cached.bytes > max_bytes - self.cache.bytes
        {
            evicted.push(self.cache.evict_oldest());
        }
        self.cache.insert(cached, limits.bounded_retention());
        evicted
    }
    /// Whether an unrecorded failure is logged: once per message, among the
    /// last 64 messages.
    fn first_report(&mut self, error: &Error) -> bool {
        let message = program_failure_message(error);
        if self.reported.contains(&message) {
            return false;
        }
        if self.reported.len() == 64 {
            self.reported.remove(0);
        }
        self.reported.push(message);
        true
    }
    /// A ticket answering `key` from its failure record, if one matches.
    fn failure_hit(&mut self, key: &Key) -> Option<Arc<Job>> {
        let index = self
            .failures
            .iter()
            .position(|failed| failed.matches(key))?;
        let failed = self.failures.remove(index);
        let ticket = Job::with_preparation(
            Outcome::Failed(failed.error.clone()),
            failed.preparation.clone(),
        );
        self.failures.push(failed);
        Some(ticket)
    }
    fn record_failure(
        &mut self,
        identities: Vec<jinnxd_shader::CompilationInput>,
        key: &Key,
        error: &Arc<Error>,
        preparation: Option<Arc<ProgramPreparationInfo>>,
        limits: CompileLimits,
    ) {
        for identity in identities {
            let bytes = identity
                .input_bytes()
                .and_then(|bytes| bytes.checked_add(size_of::<FailedProgram>()))
                .unwrap_or(usize::MAX);
            if bytes > limits.max_failure_key_bytes
                || self.failures.iter().any(|failed| {
                    failed.revision == key.revision
                        && failed.cache == key.cache
                        && failed.identity == identity
                })
            {
                continue;
            }
            while bytes > limits.max_failure_key_bytes - self.failure_bytes {
                let failed = self.failures.remove(0);
                self.failure_bytes -= failed.bytes;
            }
            self.failures.push(Arc::new(FailedProgram {
                identity,
                revision: key.revision,
                cache: key.cache.clone(),
                error: error.clone(),
                preparation: preparation.clone(),
                bytes,
            }));
            self.failure_bytes += bytes;
        }
    }
}
pub(super) struct Shared {
    disk: Mutex<Option<Arc<super::cache::ShaderDiskCache>>>,
    cache_handles: Mutex<Vec<std::sync::Weak<super::cache::ShaderDiskCache>>>,
    state: Mutex<State>,
    available: Condvar,
    diagnostics: AtomicBool,
    large_compiles: Arc<super::native::LargeCompiles>,
}

pub(super) enum Backend {
    Native(Arc<Device>),
}
enum Worker {
    Native(NativeWorker),
}
impl Worker {
    fn set_cache(&mut self, disk: Option<Arc<super::cache::ShaderDiskCache>>) {
        match self {
            Self::Native(compute) => compute.set_cache(disk),
        }
    }
    /// Takes the priority of the entry of `key`; a job without an entry is
    /// waited on.
    fn set_priority(&mut self, shared: &Shared, key: &Arc<Key>) {
        let priority = shared
            .state
            .lock()
            .unwrap()
            .entries
            .iter()
            .find(|entry| Arc::ptr_eq(&entry.key, key))
            .map_or_else(
                || JobPriority::new(Priority::Demand),
                |entry| entry.priority.clone(),
            );
        match self {
            Self::Native(compute) => compute.set_priority(priority),
        }
    }
    /// `creations` receives the program's pending handles once they exist,
    /// for the caller to complete with the outcome. `None`: `publish` lost to
    /// an inline plan adopted while this worker translated.
    #[expect(
        clippy::too_many_arguments,
        reason = "the worker combines source ownership, admission policy and publication callbacks at compilation"
    )]
    fn compile(
        &mut self,
        source: &WorkSource,
        limits: CompileLimits,
        trace: &super::diagnostics::Trace,
        publish: &dyn Fn(Arc<super::LinkedProgram>, ProgramPreparationInfo) -> bool,
        planned: Option<Planned>,
        creations: &mut Option<super::linked_program::ProgramCreations>,
        retention: Retention,
        render: bool,
        host_compute: Option<super::native::PreparedHostCompute>,
    ) -> Result<Compilation> {
        match self {
            Self::Native(compute) => match source {
                WorkSource::Compute(source) => {
                    let prepared = match host_compute {
                        Some(prepared) => prepared,
                        None => compute.prepare_host(source, limits)?,
                    };
                    let result = compute.compile_host(source, prepared, trace);
                    result.map(|p| Compilation::Ready(Artifact::Native(Arc::new(p))))
                }
                WorkSource::Program(source) => {
                    let planned = match planned {
                        Some(planned) => planned,
                        None => {
                            let store = match retention {
                                Retention::Table => TranslationStore::Regular(None),
                                Retention::Dropped => TranslationStore::Prewarm,
                            };
                            let plan = compute.plan_program(source, store, limits, trace)?;
                            let (linked, pending) = super::LinkedProgram::pending(
                                compute.device(),
                                plan.metadata(),
                                plan.preparation(),
                                crate::gal::Generation::Immediate,
                            );
                            if !render && !publish(linked.clone(), plan.preparation().clone()) {
                                return Ok(Compilation::Adopted);
                            }
                            Planned {
                                source: source.clone(),
                                phase: ProgramPhase::Sources {
                                    plan,
                                    emission: Emission::Ready(None),
                                },
                                linked,
                                creations: pending,
                            }
                        }
                    };
                    *creations = Some(planned.creations);
                    let (native, translated) = match planned.phase {
                        ProgramPhase::Sources { mut plan, emission } => {
                            let translated = match emission {
                                Emission::Ready(translated) => translated,
                                Emission::Generate { prepared, saves } => {
                                    let translated = prepared.generate()?;
                                    plan.set_sources(compute.device(), &translated, limits)?;
                                    saves.then_some(translated)
                                }
                            };
                            compute.replace_stages(&mut plan, limits);
                            if render {
                                return Ok(Compilation::Sources(Planned {
                                    source: planned.source,
                                    linked: planned.linked,
                                    creations: creations.take().expect("source creations"),
                                    phase: ProgramPhase::Sources {
                                        plan,
                                        emission: Emission::Ready(translated),
                                    },
                                }));
                            }
                            let preparation = plan.preparation().clone();
                            let native = compute.prepare_program(plan)?;
                            planned.linked.admit_native();
                            return Ok(Compilation::Native(Planned {
                                phase: ProgramPhase::Native {
                                    native,
                                    translated,
                                    preparation,
                                },
                                source: planned.source,
                                linked: planned.linked,
                                creations: creations.take().expect("native creations"),
                            }));
                        }
                        ProgramPhase::Native {
                            native, translated, ..
                        } => (native, translated),
                    };
                    compute.create_prepared(native).map(|(native, prewarm)| {
                        let save = translated
                            .and_then(|translated| compute.prepare_save(source, &translated));
                        Compilation::Ready(Artifact::Program(Arc::new(ProgramArtifact {
                            native: Ok(native),
                            linked: planned.linked,
                            save: Mutex::new(save),
                            prewarm: Mutex::new(prewarm),
                        })))
                    })
                }
            },
        }
    }
}

/// One device-bound set of workers. Shutdown joins native calls and belongs on
/// the teardown thread; neither cancellation nor close interrupts a driver call.
pub struct ComputeCompiler {
    limits: CompileLimits,
    local_dimensions: [u32; 3],
    local_invocations: u32,
    descriptor_limits: ash::vk::PhysicalDeviceLimits,
    shader_host: Option<jinnxd_shader::HostCapabilities>,
    device: Option<Arc<Device>>,
    pub(super) shared: Arc<Shared>,
    pub(super) workers: Mutex<Vec<JoinHandle<()>>>,
}
impl ComputeCompiler {
    pub fn new(device: Arc<Device>, limits: CompileLimits) -> Result<Self> {
        Self::start(limits, Backend::Native(device), |builder, task| {
            builder.spawn(task)
        })
    }
    pub(super) fn start(
        limits: CompileLimits,
        backend: Backend,
        mut spawn: impl FnMut(
            thread::Builder,
            Box<dyn FnOnce() + Send>,
        ) -> std::io::Result<JoinHandle<()>>,
    ) -> Result<Self> {
        if !limits.valid() {
            return Err(Error::InvalidComputeLimits);
        }
        let (local_dimensions, local_invocations) = match &backend {
            Backend::Native(d) => (
                d.limits().max_compute_work_group_size,
                d.limits().max_compute_work_group_invocations,
            ),
        };
        let descriptor_limits = match &backend {
            Backend::Native(device) => device.limits(),
        };
        let shader_host = match &backend {
            Backend::Native(device) => Some(device.capabilities().shader_host()),
        };
        let mut compiler = Self {
            limits,
            local_dimensions,
            local_invocations,
            descriptor_limits,
            shader_host,
            device: match &backend {
                Backend::Native(d) => Some(d.clone()),
            },
            shared: Arc::new(Shared {
                disk: Mutex::new(None),
                cache_handles: Mutex::new(Vec::new()),
                state: Mutex::new(State {
                    closed: false,
                    entries: Vec::new(),
                    input_bytes: 0,
                    cache: ReadyCache::default(),
                    saves: std::collections::VecDeque::new(),
                    failures: Vec::new(),
                    failure_bytes: 0,
                    reported: Vec::new(),
                    render_queue: None,
                }),
                available: Condvar::new(),
                diagnostics: AtomicBool::new(false),
                large_compiles: Arc::default(),
            }),
            workers: Mutex::new(Vec::new()),
        };
        for index in 0..limits.workers {
            // Worker setup and partial-startup cleanup are outside bookkeeping locks.
            let worker = match &backend {
                Backend::Native(d) => Worker::Native(NativeWorker::new(
                    d.clone(),
                    compiler.shared.large_compiles.clone(),
                )),
            };
            let shared = compiler.shared.clone();
            compiler.workers.get_mut().unwrap().push(
                spawn(
                    thread::Builder::new().name(format!("compute-compile-{index}")),
                    Box::new(move || work(shared, worker, limits)),
                )
                .map_err(Error::Worker)?,
            );
        }
        Ok(compiler)
    }
    /// Device identity for native resource owners prepared alongside shader work.
    pub fn native_device(&self) -> Option<&Arc<Device>> {
        self.device.as_ref()
    }
    /// Configure persistent records during session setup, before gameplay work.
    /// Translation and binary lookup/write then run on compilation workers.
    pub fn configure_cache(&self, config: super::ShaderCacheConfig) -> Result<()> {
        let cache = self.open_cache(config)?;
        *self.shared.disk.lock().unwrap() = Some(cache.0);
        Ok(())
    }
    /// Open process policy without changing the default for other callers.
    /// Equal policies share IO synchronization and duplicate-job identity.
    pub fn open_cache(&self, config: super::ShaderCacheConfig) -> Result<super::ShaderCacheHandle> {
        let device = self.device.as_ref().ok_or(Error::InvalidComputeInput(
            "disk cache requires a native device",
        ))?;
        let mut handles = self.shared.cache_handles.lock().unwrap();
        handles.retain(|cache| cache.strong_count() != 0);
        let live: Vec<_> = handles
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        if let Some(cache) = live.iter().find(|cache| cache.configuration() == &config) {
            return Ok(super::ShaderCacheHandle(cache.clone(), device.clone()));
        }
        let cache = super::cache::ShaderDiskCache::open(device, config)?;
        let cache = Arc::new(cache);
        handles.push(Arc::downgrade(&cache));
        Ok(super::ShaderCacheHandle(cache, device.clone()))
    }
    pub fn cache_stats(&self) -> super::ShaderCacheStats {
        self.shared
            .disk
            .lock()
            .unwrap()
            .as_ref()
            .map_or_else(Default::default, |cache| cache.stats())
    }
    /// Enable structured worker/native-call traces for this compiler.
    pub fn enable_diagnostics(&self) {
        self.shared.diagnostics.store(true, Ordering::Relaxed);
    }
    pub fn try_compile(
        &self,
        source: HostComputeSource,
        priority: Priority,
    ) -> std::result::Result<CompileTicket, CompileRejected> {
        let admission = if self.validate_compute(&source) {
            Admission::Valid
        } else {
            Admission::Invalid
        };
        self.enqueue(
            WorkSource::Compute(source),
            priority,
            admission,
            Retention::Table,
        )
        .map(CompileTicket)
        .map_err(|(reason, source)| {
            let WorkSource::Compute(source) = source else {
                unreachable!()
            };
            CompileRejected { reason, source }
        })
    }
    fn resolved_cache(&self, source: &WorkSource) -> Option<super::ShaderCacheHandle> {
        match source {
            WorkSource::Program(program) => self.program_cache(program),
            WorkSource::Compute(_) => self.default_cache(),
        }
    }
    /// The disk cache of a guest program: its scope's, else the compiler's.
    fn program_cache(&self, program: &ProgramSource) -> Option<super::ShaderCacheHandle> {
        match &program.cache_scope {
            Some(scope) => scope.clone(),
            None => self.default_cache(),
        }
    }
    /// Whether `cache`, when there is one, belongs to the compiler's device; work with a cache
    /// of another device is invalid.
    fn cache_on_device(&self, cache: Option<&super::ShaderCacheHandle>) -> bool {
        cache.is_none_or(|cache| {
            self.device
                .as_ref()
                .is_some_and(|device| Arc::ptr_eq(device, &cache.1))
        })
    }
    fn default_cache(&self) -> Option<super::ShaderCacheHandle> {
        self.shared.disk.lock().unwrap().as_ref().map(|disk| {
            super::ShaderCacheHandle(disk.clone(), self.device.as_ref().unwrap().clone())
        })
    }
    /// Whether a persistent cache exists and vertex shading does not run as compute.
    fn saves_program(&self, inline: &InlineProgram) -> bool {
        !matches!(&*inline.translated, TranslatedProgram::Graphics(program)
            if program.vertex_as_compute().is_some())
            && self
                .program_cache(&inline.source)
                .is_some_and(|cache| cache.0.configuration().persistent)
    }
    /// Prepares a cached program on a startup translation worker, which
    /// returns it to its GPU producer for ready admission. The program's
    /// earlier record goes once a saved translation serves the program.
    pub fn prepare_cached(&self, program: CachedProgram) -> Result<SourcesPrepared> {
        let CachedProgram { source, replaces } = program;
        let store = TranslationStore::Regular(replaces);
        self.prepare_sources(source, store, Retention::Table)
    }
    /// Prepares a program of the static prewarm feed, which returns it to its
    /// GPU producer for ready admission.
    pub fn prepare_static(&self, source: ProgramSource) -> Result<SourcesPrepared> {
        self.prepare_sources(source, TranslationStore::Prewarm, Retention::Dropped)
    }
    /// Snapshot-only source work.
    fn prepare_sources(
        &self,
        mut source: ProgramSource,
        store: TranslationStore,
        retention: Retention,
    ) -> Result<SourcesPrepared> {
        source.cache_scope = Some(self.program_cache(&source));
        let source = source.with_resource_query_journals();
        let mut worker = NativeWorker::new(
            self.device.as_ref().expect("native compiler").clone(),
            self.shared.large_compiles.clone(),
        );
        worker.set_cache(self.program_cache(&source).map(|cache| cache.0));
        let plan = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut plan = worker.plan_program(
                &source,
                store,
                self.limits,
                &super::diagnostics::Trace::new(self.shared.diagnostics.load(Ordering::Relaxed)),
            )?;
            worker.replace_stages(&mut plan, self.limits);
            Ok(plan)
        }))
        .unwrap_or(Err(Error::CompilePanicked))?;
        Ok(SourcesPrepared {
            source,
            plan,
            retention,
        })
    }
    /// GPU-producer half of snapshot preparation. Rejection returns the same
    /// unique ready plan, so capacity retries neither translate nor copy it.
    #[expect(
        clippy::result_large_err,
        reason = "rejection returns the unique source plan to the caller for capacity retries"
    )]
    pub fn admit_sources(
        &self,
        prepared: SourcesPrepared,
    ) -> std::result::Result<ProgramCompileTicket, SourcesRejected> {
        let SourcesPrepared {
            source,
            plan,
            retention,
        } = prepared;
        let admission = self.program_admission(&source, false);
        let (linked, creations) = super::LinkedProgram::pending(
            self.device.as_ref().expect("native compiler"),
            plan.metadata(),
            plan.preparation(),
            crate::gal::Generation::Immediate,
        );
        let planned = Planned {
            source: source.clone(),
            phase: ProgramPhase::Sources {
                plan,
                emission: Emission::Ready(None),
            },
            linked,
            creations,
        };
        self.enqueue_inner(
            WorkSource::Program(source),
            Priority::Speculative,
            admission,
            Some(planned),
            AdmissionMode::Queued,
            retention,
        )
        .map(|job| ProgramCompileTicket(job.expect("ready admission")))
        .map_err(|(reason, source, planned)| {
            let WorkSource::Program(source) = source else {
                unreachable!()
            };
            let prepared = planned.map(|planned| {
                let ProgramPhase::Sources { plan, .. } = planned.phase else {
                    unreachable!()
                };
                SourcesPrepared {
                    source,
                    plan,
                    retention,
                }
            });
            SourcesRejected { reason, prepared }
        })
    }
    pub fn try_prepare_program(
        &self,
        source: ProgramSource,
        priority: Priority,
    ) -> std::result::Result<ProgramCompileTicket, ProgramCompileRejected> {
        let admission = self.program_admission(&source, true);
        self.enqueue(
            WorkSource::Program(source),
            priority,
            admission,
            Retention::Table,
        )
        .map(ProgramCompileTicket)
        .map_err(|(reason, source)| {
            let WorkSource::Program(source) = source else {
                unreachable!()
            };
            ProgramCompileRejected { reason, source }
        })
    }
    fn program_admission(&self, source: &ProgramSource, check_source: bool) -> Admission {
        match &source.capture {
            super::program_source::ProgramCapture::Trusted {
                stages,
                layout,
                local_size,
            } => {
                if self.device.as_ref().is_some_and(|device| {
                    ShaderProgram::validate_sources(device, stages, layout).is_ok()
                }) && local_size.is_none_or(|local| self.valid_local_size(local))
                    && source.input_bytes().is_some()
                {
                    Admission::Valid
                } else {
                    Admission::Invalid
                }
            }
            super::program_source::ProgramCapture::Guest { input, .. } => {
                if !self.shader_host.is_some_and(|host| *input.host() == host) {
                    Admission::Invalid
                } else if let Some((error, record)) = self.unbuildable(source, input, check_source)
                {
                    // Static prewarm guesses are not guest requests; the
                    // session counts their rejections.
                    if source.is_static_prewarm() {
                        Admission::Invalid
                    } else {
                        Admission::Fails { error, record }
                    }
                } else {
                    Admission::Valid
                }
            }
        }
    }
    pub fn limits(&self) -> CompileLimits {
        self.limits
    }
    /// Like [`Self::lookup`], resolving uncaptured stage code words, CB1 words and texture
    /// descriptors through `queries` when checking the ready cache before falling back.
    pub fn lookup_with_queries<E>(
        &self,
        mut source: ProgramSource,
        queries: &[&dyn jinnxd_shader::StageInputQueries<AccessError = E>],
        priority: Priority,
    ) -> std::result::Result<ProgramLookup, ProgramCompileRejected> {
        let scope = self.program_cache(&source);
        source.cache_scope = Some(scope.clone());
        let admission = self.program_admission(&source, false);
        if queries.is_empty()
            || !matches!(admission, Admission::Valid)
            || !self.cache_on_device(scope.as_ref())
        {
            return self.lookup_admitted(source, admission, priority);
        }
        let key = Key {
            source: WorkSource::Program(source),
            revision: FORMAT_REVISION,
            cache: scope,
        };
        {
            let mut state = self.shared.state.lock().unwrap();
            if !state.closed
                && let Some(artifact) =
                    state
                        .cache
                        .find_with(&key, self.limits.bounded_retention(), queries)
            {
                return Ok(ProgramLookup::Ready(ProgramCompileTicket(Job::new(
                    Outcome::Ready(artifact),
                ))));
            }
        }
        let WorkSource::Program(source) = key.source else {
            unreachable!("the key holds the program source")
        };
        self.lookup_admitted(source, admission, priority)
    }
    pub fn lookup(
        &self,
        mut source: ProgramSource,
        priority: Priority,
    ) -> std::result::Result<ProgramLookup, ProgramCompileRejected> {
        source.cache_scope = Some(self.program_cache(&source));
        let admission = self.program_admission(&source, false);
        self.lookup_admitted(source, admission, priority)
    }
    /// Looks up `source`, whose cache scope is resolved, with its `admission`.
    fn lookup_admitted(
        &self,
        source: ProgramSource,
        admission: Admission,
        priority: Priority,
    ) -> std::result::Result<ProgramLookup, ProgramCompileRejected> {
        self.enqueue_inner(
            WorkSource::Program(source.clone()),
            priority,
            admission,
            None,
            AdmissionMode::Lookup,
            Retention::Table,
        )
        .map(|job| match job {
            None => ProgramLookup::Miss(source),
            Some(job) => match &*job.status.lock().unwrap() {
                Outcome::Ready(_) => ProgramLookup::Ready(ProgramCompileTicket(job.clone())),
                Outcome::Failed(_) => ProgramLookup::Failed(ProgramCompileTicket(job.clone())),
                // An unplanned job is a miss so the frontend can translate
                // inline; the pending job can adopt that plan.
                _ if job.linked.get().is_none() => ProgramLookup::Miss(source),
                _ => ProgramLookup::Joined(ProgramCompileTicket(job.clone())),
            },
        })
        .map_err(|(reason, source, _)| {
            let WorkSource::Program(source) = source else {
                unreachable!()
            };
            ProgramCompileRejected { reason, source }
        })
    }
    pub fn live_failure_candidates(&self, source: &ProgramSource) -> Vec<LiveFailureCandidate> {
        let Some(input) = source.captured_input() else {
            return Vec::new();
        };
        let cache = self.resolved_cache(&WorkSource::Program(source.clone()));
        self.shared
            .state
            .lock()
            .unwrap()
            .failures
            .iter()
            .filter(|failed| {
                failed.revision == FORMAT_REVISION
                    && failed.cache == cache
                    && compatible_failure_code(&failed.identity, input)
            })
            .cloned()
            .map(LiveFailureCandidate)
            .collect()
    }
    pub fn validate_live_failure<E>(
        &self,
        candidate: LiveFailureCandidate,
        view: &jinnxd_shader::CompilationView<'_, E>,
    ) -> jinnxd_shader::QueryResult<Option<ProgramCompileTicket>, E> {
        if !view.matches_failure(candidate.input())? {
            return Ok(None);
        }
        let mut state = self.shared.state.lock().unwrap();
        if state.closed {
            return Ok(None);
        }
        let Some(index) = state.failures.iter().position(|entry| {
            Arc::ptr_eq(entry, &candidate.0)
                && entry.revision == FORMAT_REVISION
                && entry.cache == candidate.0.cache
        }) else {
            return Ok(None);
        };
        let failed = state.failures.remove(index);
        let job = Job::with_preparation(
            Outcome::Failed(failed.error.clone()),
            failed.preparation.clone(),
        );
        state.failures.push(failed);
        Ok(Some(ProgramCompileTicket(job)))
    }
    pub fn finish_preparation(
        &self,
        source: ProgramSource,
        recorded: jinnxd_shader::CompilationInput,
        prepared: PreparedGeneration,
    ) -> Result<GeneratingProgram> {
        let source = source
            .with_captured_input(recorded)?
            .canonical_translation(&prepared);
        if source.input_bytes().is_none() {
            return Err(Error::Message("completed program size overflows".into()));
        }
        Ok(GeneratingProgram { source, prepared })
    }
    pub fn admit_prepared(
        &self,
        program: GeneratingProgram,
    ) -> std::result::Result<AdmittedProgram, ProgramCompileRejected> {
        self.admit_prepared_in(program, AdmissionMode::Inline)
    }
    /// Admits a prepared program that the workers create, for a caller that records its own
    /// commands and so never binds the program on the render thread.
    pub fn admit_prepared_on_workers(
        &self,
        program: GeneratingProgram,
    ) -> std::result::Result<AdmittedProgram, ProgramCompileRejected> {
        self.admit_prepared_in(program, AdmissionMode::InlineOnWorkers)
    }
    fn admit_prepared_in(
        &self,
        program: GeneratingProgram,
        mode: AdmissionMode,
    ) -> std::result::Result<AdmittedProgram, ProgramCompileRejected> {
        let GeneratingProgram { source, prepared } = program;
        let admission = self.program_admission(&source, true);
        let saves = !matches!(&prepared, PreparedGeneration::Graphics(p) if p.vertex_as_compute().is_some())
            && self
                .program_cache(&source)
                .is_some_and(|c| c.0.configuration().persistent);
        let planned = if matches!(admission, Admission::Valid) {
            let device = self.device.as_ref().expect("native compiler");
            let source = source.clone().with_resource_query_journals();
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                source
                    .captured_input()
                    .expect("prepared guest source")
                    .record_cached_resource_queries(&prepared);
                super::program_plan::ProgramPlan::prepared(device, &source, &prepared, self.limits)
            }))
            .unwrap_or(Err(Error::CompilePanicked));
            let plan = match result {
                Ok(plan) => plan,
                Err(error) => {
                    return Ok(AdmittedProgram {
                        ticket: self.fail_inline(&source, error, true),
                        saves: false,
                    });
                }
            };
            let (linked, creations) = super::LinkedProgram::pending(
                device,
                plan.metadata(),
                plan.preparation(),
                crate::gal::Generation::Deferred,
            );
            Some(Planned {
                source,
                phase: ProgramPhase::Sources {
                    plan,
                    emission: Emission::Generate { prepared, saves },
                },
                linked,
                creations,
            })
        } else {
            None
        };
        self.enqueue_inner(
            WorkSource::Program(source),
            Priority::Demand,
            admission,
            planned,
            mode,
            Retention::Table,
        )
        .map(|job| AdmittedProgram {
            ticket: ProgramCompileTicket(job.expect("prepared admission pushes on miss")),
            saves,
        })
        .map_err(|(reason, source, _)| {
            let WorkSource::Program(source) = source else {
                unreachable!()
            };
            ProgramCompileRejected { reason, source }
        })
    }
    /// Admits an inline translation, publishing its plan and handles before
    /// native creation runs on a worker. Capacity does not refuse demand work.
    pub fn admit_translated(
        &self,
        inline: &InlineProgram,
    ) -> std::result::Result<AdmittedProgram, ProgramCompileRejected> {
        self.admit_inline(
            inline,
            Priority::Demand,
            Retention::Table,
            AdmissionMode::Inline,
        )
    }
    /// Admits a stored translation that the workers create, for a caller that records its own
    /// commands and so never binds the program on the render thread.
    pub fn admit_translated_on_workers(
        &self,
        inline: &InlineProgram,
    ) -> std::result::Result<AdmittedProgram, ProgramCompileRejected> {
        self.admit_inline(
            inline,
            Priority::Demand,
            Retention::Table,
            AdmissionMode::InlineOnWorkers,
        )
    }
    /// Creates a prepared program from its stored translation to save shader
    /// binaries for this driver. It does not translate, enter the ready cache
    /// or save to the regular translation cache.
    pub fn admit_prewarm_translated(
        &self,
        inline: &InlineProgram,
    ) -> std::result::Result<ProgramCompileTicket, ProgramCompileRejected> {
        self.admit_inline(
            inline,
            Priority::Speculative,
            Retention::Dropped,
            AdmissionMode::Inline,
        )
        .map(|admitted| admitted.ticket)
    }
    fn admit_inline(
        &self,
        inline: &InlineProgram,
        priority: Priority,
        retention: Retention,
        mode: AdmissionMode,
    ) -> std::result::Result<AdmittedProgram, ProgramCompileRejected> {
        let table = retention == Retention::Table;
        let admission = self.program_admission(&inline.source, true);
        let saves = table && self.saves_program(inline);
        let planned = match (&admission, &self.device) {
            (Admission::Valid, Some(device)) => {
                let source = inline.source.clone().with_resource_query_journals();
                match self.plan_translated(device, &source, inline, saves) {
                    Ok(planned) => Some(planned),
                    Err(error) => {
                        return Ok(AdmittedProgram {
                            ticket: self.fail_inline(&source, error, table),
                            saves: false,
                        });
                    }
                }
            }
            _ => None,
        };
        let saves = saves && planned.is_some();
        self.enqueue_inner(
            WorkSource::Program(inline.source.clone()),
            priority,
            admission,
            planned,
            mode,
            retention,
        )
        .map(|job| AdmittedProgram {
            ticket: ProgramCompileTicket(job.expect("translated admission pushes on miss")),
            saves,
        })
        .map_err(|(reason, source, _)| {
            let WorkSource::Program(source) = source else {
                unreachable!()
            };
            ProgramCompileRejected { reason, source }
        })
    }
    /// Plan an inline translation. `source` has a query journal of its own:
    /// the queries are recorded once, here, so a planning or creation failure
    /// records the queries of this translation only.
    fn plan_translated(
        &self,
        device: &Arc<Device>,
        source: &ProgramSource,
        inline: &InlineProgram,
        saves: bool,
    ) -> Result<Planned> {
        let plan = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            super::native::input_record_queries(source, &inline.translated);
            super::program_plan::ProgramPlan::new(
                device,
                source,
                Some(&inline.translated),
                self.limits,
            )
        }))
        .unwrap_or(Err(Error::CompilePanicked))?;
        let metadata = plan.metadata();
        let (linked, creations) = super::LinkedProgram::pending(
            device,
            metadata,
            plan.preparation(),
            crate::gal::Generation::Immediate,
        );
        Ok(Planned {
            source: source.clone(),
            phase: ProgramPhase::Sources {
                plan,
                emission: Emission::Ready(saves.then(|| inline.translated.clone())),
            },
            linked,
            creations,
        })
    }
    pub fn fail_inline(
        &self,
        source: &ProgramSource,
        error: Error,
        record: bool,
    ) -> ProgramCompileTicket {
        if let (Some(cache), Some(input)) = (self.program_cache(source), source.captured_input()) {
            cache.0.dump_failure(input, &error);
        }
        let error = Arc::new(error);
        let identities = if record {
            source.failure_identities()
        } else {
            Vec::new()
        };
        let complete = !identities.is_empty();
        let key = Key {
            source: WorkSource::Program(source.clone()),
            revision: FORMAT_REVISION,
            cache: self.resolved_cache(&WorkSource::Program(source.clone())),
        };
        let mut state = self.shared.state.lock().unwrap();
        if record {
            state.record_failure(identities, &key, &error, None, self.limits);
        }
        let report = complete || state.first_report(&error);
        drop(state);
        if report {
            log_program_failure(&error);
        }
        ProgramCompileTicket(Job::with_preparation(Outcome::Failed(error), None))
    }
    /// Checks device workgroup limits, pending shader capacity and capture
    /// size overflow. A failure prevents creation and the caller skips the
    /// draw or dispatch.
    ///
    /// The flag says whether the failure can be recorded: a capture holds
    /// the code only up to what discovery has requested so far, so its
    /// failure identity also matches programs that share that code prefix.
    /// That is sound for limits on stage parameters and the stage group,
    /// which the identity keeps, but not for the size of an extended capture.
    fn unbuildable(
        &self,
        source: &ProgramSource,
        input: &jinnxd_shader::CompilationInput,
        check_source: bool,
    ) -> Option<(Error, bool)> {
        for stage in input.stages() {
            if let jinnxd_shader::StageParameters::Compute(state) = stage.parameters() {
                if !self.valid_local_size(state.local_size) {
                    return Some((
                        Error::Message(format!(
                            "compute local size {:?} is outside the device limits",
                            state.local_size
                        )),
                        true,
                    ));
                }
                if state.shared_memory_bytes > self.descriptor_limits.max_compute_shared_memory_size
                {
                    return Some((
                        Error::Message(format!(
                            "compute shared memory of {} bytes exceeds the device limit",
                            state.shared_memory_bytes
                        )),
                        true,
                    ));
                }
            }
        }
        let shaders = source.stage_count();
        if shaders > self.limits.max_pending_shaders {
            return Some((
                Error::Message(format!(
                    "program needs {shaders} shaders, above the pending shader limit of {}",
                    self.limits.max_pending_shaders
                )),
                true,
            ));
        }
        match source.input_bytes() {
            _ if !check_source => None,
            Some(_) => None,
            None => Some((
                Error::Message("captured program size overflows".into()),
                false,
            )),
        }
    }
    fn valid_local_size(&self, local: [u32; 3]) -> bool {
        local
            .iter()
            .zip(self.local_dimensions)
            .all(|(&n, limit)| n != 0 && n <= limit)
            && local
                .into_iter()
                .try_fold(1u32, |product, n| product.checked_mul(n))
                .is_some_and(|n| n <= self.local_invocations)
    }
    fn validate_compute(&self, source: &HostComputeSource) -> bool {
        source.layout.within_limits(&self.descriptor_limits)
            && source.input_bytes().is_some()
            && self.valid_local_size(source.local)
    }
    fn enqueue(
        &self,
        source: WorkSource,
        priority: Priority,
        admission: Admission,
        retention: Retention,
    ) -> std::result::Result<Arc<Job>, (CompileRejectReason, WorkSource)> {
        self.enqueue_inner(
            source,
            priority,
            admission,
            None,
            AdmissionMode::Queued,
            retention,
        )
        .map(|job| job.expect("enqueue pushes on miss"))
        .map_err(|(reason, source, _)| (reason, source))
    }
    #[expect(
        clippy::result_large_err,
        reason = "rejection returns source and planned work with their ownership intact for retry"
    )]
    fn enqueue_inner(
        &self,
        mut source: WorkSource,
        priority: Priority,
        admission: Admission,
        mut planned: Option<Planned>,
        mode: AdmissionMode,
        retention: Retention,
    ) -> std::result::Result<Option<Arc<Job>>, (CompileRejectReason, WorkSource, Option<Planned>)>
    {
        let requested_cache_scope = match &source {
            WorkSource::Program(program) => program.cache_scope.clone(),
            WorkSource::Compute(_) => None,
        };
        // Rejected requests retain the caller's policy so a retry can select
        // the current default. Only admitted work freezes the resolved scope.
        let reject = |reason, mut source, planned| {
            if let WorkSource::Program(program) = &mut source {
                program.cache_scope = requested_cache_scope.clone();
            }
            Err((reason, source, planned))
        };
        let cache = self.resolved_cache(&source);
        if !self.cache_on_device(cache.as_ref()) {
            return reject(CompileRejectReason::InvalidInput, source, planned);
        }
        if let WorkSource::Program(program) = &mut source {
            program.cache_scope = Some(cache.clone());
        }
        let bytes = source.input_bytes();
        let shader_count = source.shader_count();
        // A job larger than a whole limit can never be admitted, unlike one
        // that waits for capacity held by other work.
        let admission = match admission {
            Admission::Valid
                if mode != AdmissionMode::Lookup
                    && (shader_count == 0
                        || shader_count > self.limits.max_pending_shaders
                        || bytes.is_some_and(|bytes| bytes > self.limits.max_input_bytes)) =>
            {
                Admission::Invalid
            }
            admission => admission,
        };
        let key = Key {
            source,
            revision: FORMAT_REVISION,
            cache,
        };
        {
            let mut state = self.shared.state.lock().unwrap();
            if state.closed {
                return reject(CompileRejectReason::Closed, key.source, planned);
            }
            match admission {
                Admission::Valid => {}
                Admission::Invalid => {
                    return reject(CompileRejectReason::InvalidInput, key.source, planned);
                }
                Admission::Fails { error, record } => {
                    if let Some(ticket) = state.failure_hit(&key) {
                        return Ok(Some(ticket));
                    }
                    drop(state);
                    return Ok(Some(self.fail_admission(&key, error, record)));
                }
            }
            // A disposed uncached renderer result is not reused. A genuine
            // pending cache obligation can supply a new CPU receiver without
            // reconstructing its native programs or changing their identity.
            for entry in &mut state.entries {
                if !entry.key.joined_by(&key) {
                    continue;
                }
                let Some(job) = entry.job.join() else {
                    continue;
                };
                if !matches!(*job.status.lock().unwrap(), Outcome::Pending) {
                    continue;
                }
                match priority {
                    Priority::Demand => entry.demand(&self.shared),
                    Priority::Background => entry.background_programs += 1,
                    Priority::Speculative => {}
                }
                if retention == Retention::Table {
                    entry.retention = Retention::Table;
                    if let JobOwner::Renderer { cached, .. } = &mut entry.job {
                        *cached = job.linked.get().cloned();
                    }
                }
                // Existing standalone translation can adopt an inline plan.
                if job.linked.get().is_none()
                    && let Some(planned) = planned.take()
                    && job.publish(planned.linked.clone(), planned.preparation().clone())
                {
                    entry.planned = Some(planned);
                }
                return Ok(Some(job));
            }
            if let Some(artifact) = state.cache.find(&key, self.limits.bounded_retention()) {
                return Ok(Some(Job::new(Outcome::Ready(artifact))));
            }
            if let Some(ticket) = state.failure_hit(&key) {
                return Ok(Some(ticket));
            }
            if mode == AdmissionMode::Lookup {
                return Ok(None);
            }
            // Capacity limits apply only to queued speculative work; demand
            // and inline work are admitted without this capacity check.
            if priority == Priority::Speculative
                && mode == AdmissionMode::Queued
                && let Some(reason) = self.capacity_rejection(&state, bytes.unwrap(), shader_count)
            {
                return reject(reason, key.source, planned);
            }
            let bytes = bytes.unwrap();
            let render = matches!(&key.source, WorkSource::Program(source) if matches!(source.capture, super::program_source::ProgramCapture::Guest { .. }))
                && mode != AdmissionMode::InlineOnWorkers
                && state.render_queue.is_some()
                && planned.is_some();
            let job = match &planned {
                Some(planned) => Job::create(
                    Outcome::Pending,
                    planned
                        .linked
                        .program()
                        .source_completion()
                        .is_none()
                        .then(|| Arc::new(planned.preparation().clone())),
                    Some(planned.linked.clone()),
                    render,
                ),
                None => Job::new(Outcome::Pending),
            };
            let backend = matches!(&key.source, WorkSource::Compute(_))
                || matches!(&key.source, WorkSource::Program(source) if matches!(source.capture, super::program_source::ProgramCapture::Trusted { .. }));
            let ready = render
                && planned.as_ref().is_some_and(|planned| {
                    matches!(
                        planned.phase,
                        ProgramPhase::Sources {
                            emission: Emission::Ready(_),
                            ..
                        }
                    )
                });
            let deferred = render
                && planned.as_ref().is_some_and(|planned| {
                    matches!(
                        planned.phase,
                        ProgramPhase::Sources {
                            emission: Emission::Generate { .. },
                            ..
                        }
                    )
                });
            let generation = !backend
                && matches!(&key.source, WorkSource::Program(_))
                && planned.as_ref().is_none_or(|planned| {
                    matches!(
                        planned.phase,
                        ProgramPhase::Sources {
                            emission: Emission::Generate { .. },
                            ..
                        }
                    )
                });
            let key = Arc::new(key);
            let parts = if render {
                let planned = planned.as_mut().expect("renderer plan");
                planned
                    .linked
                    .roles()
                    .map(|role| {
                        let compilation = Arc::new(ProgramCompilation {
                            sources: job.publication.shared().clone(),
                            role,
                            admitted: OnceLock::new(),
                            complete: OnceLock::new(),
                        });
                        let program = planned.linked.role(role).program();
                        state
                            .render_queue
                            .as_ref()
                            .expect("renderer owner")
                            .commands
                            .bind_program(program);
                        program.track_compilation(compilation.clone());
                        RenderPart {
                            role,
                            compilation,
                            phase: PartPhase::Awaiting(planned.creations.take(role)),
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let generation_plan = if generation { planned.take() } else { None };
            if ready {
                let planned = planned.take().expect("ready guest plan");
                let ProgramPhase::Sources {
                    plan,
                    emission: Emission::Ready(translated),
                } = planned.phase
                else {
                    unreachable!()
                };
                job.publication.lock().unwrap().generated = Some(Generated {
                    source: WorkSource::Program(planned.source),
                    result: Ok(ReadySources { plan, translated }),
                });
                job.publication
                    .set(SourceState::Ready)
                    .expect("new source publication");
            }
            state.entries.push(Entry {
                key: key.clone(),
                job: if render {
                    JobOwner::Renderer {
                        receiver: Arc::downgrade(&job),
                        cached: (retention == Retention::Table)
                            .then(|| job.linked.get().expect("cache program").clone()),
                    }
                } else {
                    JobOwner::Pending(job.clone())
                },
                priority: JobPriority::new(priority),
                retention,
                save: None,
                running: generation || backend,
                background_programs: usize::from(priority == Priority::Background),
                lift: None,
                bytes,
                planned,
                render,
                host_compute: None,
                parts,
            });
            state.input_bytes += bytes;
            let create = if ready || deferred {
                let queue = state.render_queue.as_mut().expect("render queue exists");
                let requests = || {
                    job.linked
                        .get()
                        .expect("render metadata")
                        .roles()
                        .map(|role| {
                            job.linked
                                .get()
                                .expect("render metadata")
                                .role(role)
                                .program()
                                .compilation()
                                .clone()
                        })
                };
                let commands = if ready {
                    let requests: smallvec::SmallVec<[Arc<ProgramCompilation>; 3]> =
                        requests().collect();
                    queue
                        .incoming
                        .lock()
                        .unwrap()
                        .extend(requests.iter().cloned());
                    CreationCommands::Ready(requests)
                } else {
                    queue.incoming.lock().unwrap().extend(requests());
                    CreationCommands::Pending
                };
                Some((queue.commands.clone(), commands))
            } else {
                None
            };
            let rejection_key = create.as_ref().map(|_| key.clone());
            if !(generation || backend || ready || priority == Priority::Background) {
                self.shared.available.notify_one();
            }
            drop(state);
            if backend {
                self.prepare_backend(&key, &job);
            } else if generation {
                let shared = self.shared.clone();
                let device = self.device.as_ref().expect("native compiler").clone();
                let generation_job = job.clone();
                let limits = self.limits;
                rayon::spawn(move || {
                    let large_compiles = shared.large_compiles.clone();
                    let mut worker = Worker::Native(NativeWorker::new(device, large_compiles));
                    work_job(
                        &shared,
                        &mut worker,
                        limits,
                        key,
                        generation_job,
                        generation_plan,
                        retention,
                        render,
                        None,
                    );
                });
            }
            if let Some((commands, requests)) = create {
                let failed = match requests {
                    CreationCommands::Ready(requests) => requests.into_iter().any(|request| {
                        commands
                            .create(ProgramRequest(ProgramRequestKind::Ready(request)))
                            .is_err()
                    }),
                    CreationCommands::Pending => {
                        job.linked.get().expect("render metadata").roles().any(|_| {
                            commands
                                .create(ProgramRequest(ProgramRequestKind::Pending))
                                .is_err()
                        })
                    }
                };
                if failed {
                    cancel_job(&self.shared, &job, false);
                    let key = rejection_key.as_ref().expect("render creation key");
                    let WorkSource::Program(source) = &key.source else {
                        unreachable!("render program")
                    };
                    return reject(
                        CompileRejectReason::Closed,
                        WorkSource::Program(source.clone()),
                        None,
                    );
                }
            }
            Ok(Some(job))
        }
    }
    fn prepare_backend(&self, key: &Arc<Key>, job: &Arc<Job>) {
        let device = self.device.as_ref().expect("native compiler");
        let worker = NativeWorker::new(device.clone(), self.shared.large_compiles.clone());
        let prepared =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match &key.source {
                WorkSource::Compute(source) => worker
                    .prepare_host(source, self.limits)
                    .map(BackendPrepared::Compute),
                WorkSource::Program(source) => {
                    let plan =
                        super::program_plan::ProgramPlan::new(device, source, None, self.limits)?;
                    let preparation = plan.preparation().clone();
                    let (linked, creations) = super::LinkedProgram::pending(
                        device,
                        plan.metadata(),
                        plan.preparation(),
                        crate::gal::Generation::Immediate,
                    );
                    let native = worker.prepare_program(plan)?;
                    Ok(BackendPrepared::Program(Planned {
                        source: source.clone(),
                        linked,
                        creations,
                        phase: ProgramPhase::Native {
                            native,
                            translated: None,
                            preparation,
                        },
                    }))
                }
            }))
            .unwrap_or(Err(Error::CompilePanicked));
        let state = self.shared.state.lock().unwrap();
        let index = state
            .entries
            .iter()
            .position(|e| e.job.matches(job))
            .expect("backend preparation entry");
        let pending = !state.closed && matches!(*job.status.lock().unwrap(), Outcome::Pending);
        match prepared {
            Ok(prepared) if pending => {
                let mut state = state;
                let entry = &mut state.entries[index];
                match prepared {
                    BackendPrepared::Compute(compute) => entry.host_compute = Some(compute),
                    BackendPrepared::Program(program) => {
                        program.linked.admit_native();
                        entry
                            .job
                            .pending()
                            .expect("pending backend job")
                            .publish(program.linked.clone(), program.preparation().clone());
                        entry.planned = Some(program);
                    }
                }
                entry.running = false;
                self.shared.available.notify_one();
            }
            result => {
                let (outcome, discarded) = match result {
                    Err(error) if pending => (Outcome::Failed(Arc::new(error)), None),
                    result => (Outcome::Cancelled, Some(result)),
                };
                let finished = Finished::new(key, &key.source, outcome);
                finished.retire(&self.shared, state, index, job, None, self.limits);
                drop(discarded);
            }
        }
    }
    /// A failed ticket for a program this host cannot build; the failure is
    /// recorded when `record` allows it, and reported.
    fn fail_admission(&self, key: &Key, error: Error, record: bool) -> Arc<Job> {
        let error = Arc::new(error);
        // Admission identities keep parameters without probing guest code.
        let identities = match &key.source {
            WorkSource::Program(program) if record => program
                .captured_input()
                .and_then(|input| input.admission_failure_identity())
                .into_iter()
                .collect(),
            _ => Vec::new(),
        };
        let mut state = self.shared.state.lock().unwrap();
        let report = if record {
            state.record_failure(identities, key, &error, None, self.limits);
            true
        } else {
            state.first_report(&error)
        };
        drop(state);
        if report {
            log_program_failure(&error);
        }
        Job::with_preparation(Outcome::Failed(error), None)
    }
    /// Why queued work has no room for a request of this size.
    fn capacity_rejection(
        &self,
        state: &State,
        bytes: usize,
        shader_count: usize,
    ) -> Option<CompileRejectReason> {
        let pending_shaders: usize = state
            .entries
            .iter()
            .map(|entry| entry.key.source.shader_count())
            .sum();
        if state.entries.len() >= self.limits.max_jobs {
            Some(CompileRejectReason::JobsFull)
        } else if state.entries.iter().filter(|entry| entry.queued()).count()
            >= self.limits.max_queued
        {
            Some(CompileRejectReason::QueueFull)
        } else if bytes
            > self
                .limits
                .max_input_bytes
                .saturating_sub(state.input_bytes)
        {
            Some(CompileRejectReason::InputBytesFull)
        } else if shader_count
            > self
                .limits
                .max_pending_shaders
                .saturating_sub(pending_shaders)
        {
            Some(CompileRejectReason::ShadersFull)
        } else {
            None
        }
    }
    pub fn cancel_shared(&self, ticket: &CompileTicket) -> bool {
        cancel_job(&self.shared, &ticket.0, false)
    }
    pub fn cancel_program_shared(&self, ticket: &ProgramCompileTicket) -> bool {
        cancel_job(&self.shared, &ticket.0, false)
    }
    /// Relinquish speculative work. An ordered ready render creation finishes
    /// without table retention; other unshared speculative work is cancelled.
    pub fn cancel_speculative_program(&self, ticket: &ProgramCompileTicket) -> bool {
        cancel_job(&self.shared, &ticket.0, true)
    }
    /// Drops the programs and failures kept for the disk cache `cache`, at the end of the game
    /// it belongs to. Work still in progress for it ends without being kept. A game without a
    /// disk cache passes `None`, which stands for every program without one.
    pub fn release_programs(&self, cache: Option<&super::ShaderCacheHandle>) {
        let mut state = self.shared.state.lock().unwrap();
        for entry in &mut state.entries {
            if entry.key.cache.as_ref() == cache {
                entry.retention = Retention::Dropped;
            }
        }
        let programs = state.cache.release(cache);
        let failures: Vec<_> = state
            .failures
            .extract_if(.., |failed| failed.cache.as_ref() == cache)
            .collect();
        state.failure_bytes -= failures.iter().map(|failed| failed.bytes).sum::<usize>();
        // Native programs are destroyed without the state lock.
        drop(state);
        drop((programs, failures));
    }
    pub fn close(&self) {
        let mut state = self.shared.state.lock().unwrap();
        state.closed = true;
        for entry in &state.entries {
            if let Some(job) = entry.job.receiver() {
                let mut status = job.status.lock().unwrap();
                if matches!(*status, Outcome::Pending) {
                    *status = Outcome::Cancelled;
                    if entry.render {
                        job.publication.retire();
                    }
                    job.done.notify_all();
                }
            }
        }
        let mut removed = Vec::new();
        let mut sources = Vec::new();
        let mut parts = Vec::new();
        for entry in &mut state.entries {
            entry.discard_unstarted(&mut parts);
        }
        let mut index = 0;
        while index < state.entries.len() {
            let entry = &mut state.entries[index];
            if let Some(part) = entry.parts.first() {
                sources.extend(
                    part.compilation
                        .sources
                        .publication
                        .lock()
                        .unwrap()
                        .generated
                        .take(),
                );
            } else if let Some(job) = entry.job.pending() {
                sources.extend(job.publication.lock().unwrap().generated.take());
            }
            if entry.active() {
                index += 1;
            } else {
                removed.push(state.entries.remove(index));
            }
        }
        state.input_bytes = state.entries.iter().map(|e| e.bytes).sum();
        let cache = std::mem::take(&mut state.cache);
        state.failures.clear();
        state.failure_bytes = 0;
        self.shared.available.notify_all();
        drop(state);
        drop((removed, sources, parts, cache));
    }
    pub fn shutdown(&mut self) {
        self.shutdown_shared();
    }
    /// Shared owners can close admission and join the same pool without unique
    /// Arc ownership. Concurrent teardown returns only after every worker joins.
    pub fn shutdown_shared(&self) {
        self.close();
        // Workers own Shared, never this mutex. Keep it through the joins to
        // serialize concurrent shutdown callers; no cache/job/guest lock is held.
        for worker in self.workers.lock().unwrap().drain(..) {
            let _ = worker.join();
        }
        {
            let mut state = self.shared.state.lock().unwrap();
            while !state.entries.is_empty() {
                state = self.shared.available.wait(state).unwrap();
            }
        }
        let caches: Vec<_> = self
            .shared
            .cache_handles
            .lock()
            .unwrap()
            .iter()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        for cache in caches {
            if let Err(error) = cache.flush() {
                log::error!("shader cache teardown: {error}");
            }
        }
    }
}
impl Drop for ComputeCompiler {
    fn drop(&mut self) {
        self.shutdown();
    }
}
fn cancel_job(shared: &Shared, job: &Arc<Job>, speculative_only: bool) -> bool {
    let mut state = shared.state.lock().unwrap();
    let Some(index) = state.entries.iter().position(|e| e.job.matches(job)) else {
        return false;
    };
    let entry = &mut state.entries[index];
    if speculative_only {
        if entry.priority.get() != Priority::Speculative {
            return false;
        }
        if entry.render && matches!(job.publication.get(), Some(SourceState::Ready)) {
            entry.retention = Retention::Dropped;
            let cached = match &mut entry.job {
                JobOwner::Renderer { cached, .. } => cached.take(),
                _ => None,
            };
            drop(state);
            drop(cached);
            return true;
        }
        if Arc::strong_count(job) > 2 + usize::from(entry.running) {
            return false;
        }
    }
    cancel_entry(shared, state, index, job)
}
/// Cancels the entry at `index`, whose job is `job`. False when it ended.
fn cancel_entry(
    shared: &Shared,
    mut state: std::sync::MutexGuard<'_, State>,
    index: usize,
    job: &Arc<Job>,
) -> bool {
    let entry = &mut state.entries[index];
    let mut status = job.status.lock().unwrap();
    if !matches!(*status, Outcome::Pending) {
        return false;
    }
    *status = Outcome::Cancelled;
    if entry.render {
        job.publication.retire();
    }
    job.done.notify_all();
    drop(status);
    let mut parts = Vec::new();
    entry.discard_unstarted(&mut parts);
    let owner = std::mem::replace(&mut entry.job, JobOwner::Cancelled);
    let running = entry.active();
    let generated = job.publication.lock().unwrap().generated.take();
    let removed = if !running {
        let entry = state.entries.remove(index);
        state.input_bytes -= entry.bytes;
        Some(entry)
    } else {
        None
    };
    let closed = state.closed;
    drop(state);
    drop((removed, generated, parts, owner));
    if closed {
        shared.available.notify_all();
    }
    true
}

#[expect(
    clippy::large_enum_variant,
    reason = "queued work transfers a complete job plan or native part to its worker"
)]
enum NextWork {
    Job(
        Arc<Key>,
        Arc<Job>,
        Option<Planned>,
        Retention,
        bool,
        Option<super::native::PreparedHostCompute>,
    ),
    Part(Arc<Key>, ProgramRole, NativePart),
    Save(TranslationSave),
}
fn work(shared: Arc<Shared>, mut worker: Worker, limits: CompileLimits) {
    while let Some(next) = next_job(&shared) {
        run(&shared, &mut worker, limits, next);
    }
}
fn run(shared: &Arc<Shared>, worker: &mut Worker, limits: CompileLimits, work: NextWork) {
    match work {
        NextWork::Job(key, job, planned, retention, render, host_compute) => work_job(
            shared,
            worker,
            limits,
            key,
            job,
            planned,
            retention,
            render,
            host_compute,
        ),
        NextWork::Part(key, role, part) => work_part(shared, worker, limits, key, role, part),
        NextWork::Save(save) => work_save(worker, save),
    }
    // An idle worker keeps no ended game's disk cache open.
    worker.set_cache(None);
}
fn work_save(worker: &mut Worker, save: TranslationSave) {
    let TranslationSave { source, translated } = save;
    let cache = source.cache_scope.as_ref().and_then(Option::as_ref);
    worker.set_cache(cache.map(|cache| cache.0.clone()));
    let Worker::Native(worker) = worker;
    let prepared = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        worker.prepare_save(&source, &*translated.read(cache)?)
    }));
    match prepared {
        Ok(Some(save)) => save.write(),
        Ok(None) => {}
        Err(_) => log::error!(target: "Gpu", "Saving a translated shader program panicked"),
    }
}
fn work_part(
    shared: &Shared,
    worker: &mut Worker,
    limits: CompileLimits,
    key: Arc<Key>,
    role: ProgramRole,
    part: NativePart,
) {
    worker.set_cache(key.cache.as_ref().map(|cache| cache.0.clone()));
    worker.set_priority(shared, &key);
    let NativePart {
        native,
        translated,
        creation,
    } = part;
    let Worker::Native(worker) = worker;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (native, prewarm) = worker.create_prepared(native)?;
        let WorkSource::Program(source) = &key.source else {
            unreachable!("render program")
        };
        let save = translated.and_then(|translated| worker.prepare_save(source, &translated));
        Ok((native, save, prewarm))
    }))
    .unwrap_or(Err(Error::CompilePanicked))
    .map_err(Arc::new);
    let (native, save, prewarm) = match result {
        Ok((native, save, prewarm)) => (Ok(native), save, prewarm),
        Err(error) => (Err(error), None, None),
    };
    let mut state = shared.state.lock().unwrap();
    let index = state
        .entries
        .iter()
        .position(|entry| Arc::ptr_eq(&entry.key, &key))
        .expect("native role entry");
    let entry = &mut state.entries[index];
    let part = entry
        .parts
        .iter_mut()
        .find(|part| part.role == role)
        .expect("native role");
    assert!(matches!(part.phase, PartPhase::Running));
    part.phase = PartPhase::Finished;
    let cancelled = entry.job.cancelled();
    let retire = entry
        .parts
        .iter()
        .all(|part| matches!(part.phase, PartPhase::Finished));
    let report_child =
        role != ProgramRole::Main && !cancelled && !state.closed && !key.source.is_static_prewarm();
    if role == ProgramRole::Main && !cancelled && !state.closed {
        let job = state.entries[index].job.receiver();
        let linked = state.entries[index]
            .job
            .cached()
            .cloned()
            .or_else(|| job.as_ref().and_then(|job| job.linked.get().cloned()));
        if let Some(linked) = linked {
            let artifact = Artifact::Program(Arc::new(ProgramArtifact {
                native: native.clone(),
                linked,
                save: Mutex::new(save),
                prewarm: Mutex::new(prewarm),
            }));
            let finished = Finished::new(&key, &key.source, Outcome::Ready(artifact));
            drop(key);
            finished.publish(shared, state, index, job.as_deref(), None, limits, retire);
        } else if retire {
            drop(key);
            retire_render_entry(shared, state, index);
        } else {
            let owner = std::mem::replace(&mut state.entries[index].job, JobOwner::Published);
            drop(key);
            drop(state);
            drop(owner);
        }
    } else if retire {
        if let Some(job) = state.entries[index].job.receiver() {
            let finished = Finished::new(&key, &key.source, Outcome::Cancelled);
            drop(key);
            finished.retire(shared, state, index, &job, None, limits);
        } else {
            drop(key);
            retire_render_entry(shared, state, index);
        }
    } else {
        drop(key);
        drop(state);
    }
    if report_child && let Err(error) = &native {
        log_program_failure(error);
    }
    creation.complete(native);
}
/// Final sibling retirement has no frontend result left to publish. It owns
/// only canonical input accounting, CPU source data and independent role tasks.
fn retire_render_entry(shared: &Shared, mut state: std::sync::MutexGuard<'_, State>, index: usize) {
    let entry = state.entries.remove(index);
    state.input_bytes -= entry.bytes;
    let sources = entry
        .parts
        .first()
        .expect("render roles")
        .compilation
        .sources
        .publication
        .lock()
        .unwrap()
        .generated
        .take();
    let closed = state.closed;
    drop(state);
    if closed {
        shared.available.notify_all();
    }
    drop((entry, sources));
}
#[expect(
    clippy::too_many_arguments,
    reason = "job execution carries its queued plan and retention policy through capture retries"
)]
fn work_job(
    shared: &Arc<Shared>,
    worker: &mut Worker,
    limits: CompileLimits,
    key: Arc<Key>,
    job: Arc<Job>,
    mut planned: Option<Planned>,
    retention: Retention,
    render: bool,
    mut host_compute: Option<super::native::PreparedHostCompute>,
) {
    worker.set_cache(key.cache.as_ref().map(|cache| cache.0.clone()));
    worker.set_priority(shared, &key);
    loop {
        // Resource journals are private to this worker; queued captures
        // stay immutable. An inline plan carries the journal its
        // admission recorded.
        let worker_source = match (&planned, &key.source) {
            (Some(planned), _) => WorkSource::Program(planned.source.clone()),
            (None, WorkSource::Program(source)) => {
                WorkSource::Program(source.clone().with_resource_query_journals())
            }
            (None, WorkSource::Compute(source)) => WorkSource::Compute(source.clone()),
        };
        let native = planned
            .as_ref()
            .is_some_and(|p| matches!(p.phase, ProgramPhase::Native { .. }));
        let mut creations = None;
        let outcome = attempt(
            shared,
            worker,
            &job,
            &worker_source,
            limits,
            planned.take(),
            &mut creations,
            retention,
            render,
            host_compute.take(),
        );
        let outcome = match outcome {
            Attempt::Native(planned) => {
                let mut state = shared.state.lock().unwrap();
                let index = state
                    .entries
                    .iter()
                    .position(|e| Arc::ptr_eq(&e.key, &key))
                    .expect("generated native entry");
                if state.closed || state.entries[index].job.cancelled() {
                    let key = state.entries[index].key.clone();
                    Finished::new(&key, &worker_source, Outcome::Cancelled).retire(
                        shared,
                        state,
                        index,
                        &job,
                        Some(planned.creations),
                        limits,
                    );
                } else {
                    let entry = &mut state.entries[index];
                    entry.planned = Some(planned);
                    entry.running = false;
                    entry.lift = None;
                    shared.available.notify_one();
                }
                break;
            }
            outcome => outcome,
        };
        if render {
            match outcome {
                Attempt::Sources(planned) => {
                    park_sources(shared, job, key, worker_source, Ok(planned), limits);
                    break;
                }
                Attempt::Finished(Outcome::Failed(error))
                    if !native && matches!(job.publication, SourcePublication::Shared(_)) =>
                {
                    park_sources(shared, job, key, worker_source, Err(error), limits);
                    break;
                }
                _ => {}
            }
        }
        let Attempt::Finished(outcome) = outcome else {
            unreachable!()
        };
        let finished = Finished::new(&key, &worker_source, outcome);
        drop(worker_source);
        let mut state = shared.state.lock().unwrap();
        let index = state
            .entries
            .iter()
            .position(|e| Arc::ptr_eq(&e.key, &key))
            .unwrap();
        // An inline translation adopted while this worker translated is
        // created in place of a worker translation that did not finish.
        if !matches!(finished.outcome, Outcome::Ready(_))
            && let Some(adopted) = state.entries[index].planned.take()
        {
            planned = Some(adopted);
            continue;
        }
        drop(key);
        finished.retire(shared, state, index, &job, creations, limits);
        break;
    }
}

/// The next queued entry, Demand work first, or translation to save; `None` once the compiler
/// is closed and the translations are saved.
fn next_job(shared: &Shared) -> Option<NextWork> {
    let mut state = shared.state.lock().unwrap();
    loop {
        let queued = |priority: fn(Priority) -> bool| {
            state
                .entries
                .iter()
                .position(|entry| entry.queued() && priority(entry.priority.get()))
        };
        let demanded = queued(|priority| priority == Priority::Demand);
        let speculative = queued(|priority| priority == Priority::Speculative);
        if (state.closed || demanded.is_none())
            && let Some(save) = state.saves.pop_front()
        {
            return Some(NextWork::Save(save));
        }
        if state.closed {
            return None;
        }
        if let Some(index) = demanded.or(speculative) {
            return Some(state.entries[index].start());
        }
        state = shared.available.wait(state).unwrap();
    }
}
/// Compile one entry. `Pending`: an inline plan was adopted while this worker
/// translated, and the worker creates that plan instead of its own.
#[expect(
    clippy::too_many_arguments,
    reason = "one compilation attempt coordinates job publication, source ownership and native preparation"
)]
fn attempt(
    shared: &Shared,
    worker: &mut Worker,
    job: &Job,
    source: &WorkSource,
    limits: CompileLimits,
    planned: Option<Planned>,
    creations: &mut Option<super::linked_program::ProgramCreations>,
    retention: Retention,
    render: bool,
    host_compute: Option<super::native::PreparedHostCompute>,
) -> Attempt {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        worker.compile(
            source,
            limits,
            &super::diagnostics::Trace::new(shared.diagnostics.load(Ordering::Relaxed)),
            &|linked, info| job.publish(linked, info),
            planned,
            creations,
            retention,
            render,
            host_compute,
        )
    }));
    let outcome = match result {
        Ok(Ok(Compilation::Ready(artifact))) => Outcome::Ready(artifact),
        Ok(Ok(Compilation::Adopted)) => Outcome::Pending,
        Ok(Ok(Compilation::Sources(planned))) => return Attempt::Sources(planned),
        Ok(Ok(Compilation::Native(planned))) => return Attempt::Native(planned),
        Ok(Err(error)) if needs_capture(&error) => Outcome::CaptureRequired(Arc::new(error)),
        Ok(Err(error)) => Outcome::Failed(Arc::new(error)),
        Err(_) => Outcome::Failed(Arc::new(Error::CompilePanicked)),
    };
    Attempt::Finished(outcome)
}
enum Attempt {
    Finished(Outcome),
    Sources(Planned),
    Native(Planned),
}
fn park_sources(
    shared: &Shared,
    job: Arc<Job>,
    key: Arc<Key>,
    source: WorkSource,
    result: std::result::Result<Planned, Arc<Error>>,
    limits: CompileLimits,
) {
    let result = result.map(|planned| {
        let ProgramPhase::Sources {
            plan,
            emission: Emission::Ready(translated),
        } = planned.phase
        else {
            unreachable!()
        };
        ReadySources { plan, translated }
    });
    let mut state = shared.state.lock().unwrap();
    let index = state
        .entries
        .iter()
        .position(|e| Arc::ptr_eq(&e.key, &key))
        .expect("generating entry");
    if state.closed
        || state.render_queue.is_none()
        || !matches!(*job.status.lock().unwrap(), Outcome::Pending)
    {
        let outcome = Outcome::Cancelled;
        let key = state.entries[index].key.clone();
        drop(state);
        let finished = Finished::new(&key, &source, outcome);
        drop((source, result));
        let state = shared.state.lock().unwrap();
        let index = state
            .entries
            .iter()
            .position(|e| Arc::ptr_eq(&e.key, &key))
            .expect("cancelled generation entry");
        finished.retire(shared, state, index, &job, None, limits);
        return;
    }
    drop(key);
    let source_state = if result.is_ok() {
        SourceState::Ready
    } else {
        SourceState::Faulted
    };
    state.entries[index].running = false;
    let publication = job.publication.shared().clone();
    publication.publication.lock().unwrap().generated = Some(Generated { source, result });
    // Source work releases its native-capable receiver before making native
    // construction eligible. Its final capture is the CPU-only task mailbox.
    drop(job);
    publication
        .publish(source_state)
        .expect("single source publication");
}
/// A worker's outcome with what its retirement records, prepared before the
/// state lock is taken.
struct Finished {
    outcome: Outcome,
    retained_key: Arc<Key>,
    retained_bytes: usize,
    failure: Vec<jinnxd_shader::CompilationInput>,
    incomplete_resource_identity: bool,
}
impl Finished {
    fn new(key: &Arc<Key>, source: &WorkSource, outcome: Outcome) -> Self {
        let retained_key = match (&key.source, &outcome) {
            (WorkSource::Program(source), Outcome::Ready(Artifact::Program(program))) => {
                Arc::new(Key {
                    source: WorkSource::Program(
                        source.specialization_only(program.linked.metadata()),
                    ),
                    revision: key.revision,
                    cache: key.cache.clone(),
                })
            }
            _ => key.clone(),
        };
        let retained_bytes = retained_key.source.input_bytes().unwrap_or(usize::MAX);
        // Static prewarm failures are kept by the disk cache instead.
        let failure = match (source, &outcome) {
            (WorkSource::Program(source), Outcome::Failed(_)) if !source.is_static_prewarm() => {
                source.failure_identities()
            }
            _ => Vec::new(),
        };
        let incomplete_resource_identity = failure.is_empty()
            && matches!(source, WorkSource::Program(source) if source.captured_input().is_some() && !source.is_static_prewarm());
        Self {
            outcome,
            retained_key,
            retained_bytes,
            failure,
            incomplete_resource_identity,
        }
    }
    /// Retire the entry: publish the outcome, cache or record it, report a
    /// failure, then complete the program's handles. The render thread may
    /// wait for those handles at a draw, so they complete last.
    fn retire(
        self,
        shared: &Shared,
        state: std::sync::MutexGuard<'_, State>,
        index: usize,
        job: &Job,
        creations: Option<super::linked_program::ProgramCreations>,
        limits: CompileLimits,
    ) {
        self.publish(shared, state, index, Some(job), creations, limits, true);
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "publication updates locked compiler state and completes or retires the admitted job"
    )]
    fn publish(
        self,
        shared: &Shared,
        mut state: std::sync::MutexGuard<'_, State>,
        index: usize,
        job: Option<&Job>,
        creations: Option<super::linked_program::ProgramCreations>,
        limits: CompileLimits,
        retire: bool,
    ) {
        let Self {
            mut outcome,
            retained_key,
            retained_bytes,
            failure,
            incomplete_resource_identity,
        } = self;
        let created = creations.as_ref().and_then(|_| match &outcome {
            Outcome::Ready(Artifact::Program(program)) => Some(program.native.clone()),
            Outcome::Failed(error) => Some(Err(error.clone())),
            _ => None,
        });
        let mut evicted = Vec::new();
        let mut entry = retire.then(|| state.entries.remove(index));
        let mut save = None;
        if let Some(entry) = &mut entry {
            state.input_bytes -= entry.bytes;
            save = entry.save.take();
        }
        let active = entry.as_ref().unwrap_or_else(|| &state.entries[index]);
        let (key, retention, render) = (active.key.clone(), active.retention, active.render);
        let demanded = active.priority.demanded();
        // State -> job is the only nested lock order. Cache publication and
        // in-flight retirement are atomic to prevent a duplicate admission gap.
        let frame = active
            .parts
            .first()
            .map(|part| part.compilation.sources.clone());
        let mut publication = match &frame {
            Some(frame) => frame.publication.lock().unwrap(),
            None => job
                .expect("standalone result receiver")
                .publication
                .lock()
                .unwrap(),
        };
        let preparation = publication.preparation.clone();
        let sources = retire.then(|| publication.generated.take()).flatten();
        drop(publication);
        let mut status = job.map(|job| job.status.lock().unwrap());
        let mut failed = None;
        if status
            .as_ref()
            .is_none_or(|status| matches!(**status, Outcome::Pending))
        {
            if let Outcome::Failed(ref error) = outcome {
                state.record_failure(failure, &key, error, preparation, limits);
                if (demanded || !key.source.is_static_prewarm())
                    && (!incomplete_resource_identity || state.first_report(error))
                {
                    failed = Some(error.clone());
                }
            }
            if let Outcome::Ready(Artifact::Program(program)) = &outcome
                && let Err(error) = &program.native
            {
                failed = Some(error.clone());
            }
            if let Outcome::Ready(ref artifact) = outcome
                && retention == Retention::Table
            {
                let cached = Cached {
                    key: retained_key,
                    artifact: artifact.clone(),
                    bytes: retained_bytes,
                };
                evicted = state.retain(cached, limits);
                if let Some(save) = save {
                    state.saves.push_back(save);
                    shared.available.notify_one();
                }
            }
            if let Some(status) = &mut status {
                std::mem::swap(&mut **status, &mut outcome);
                job.expect("result receiver").done.notify_all();
            }
        }
        let terminal = status
            .as_ref()
            .is_none_or(|status| !matches!(**status, Outcome::Pending));
        let published = status.as_ref().map_or_else(
            || matches!(outcome, Outcome::Ready(_)),
            |status| matches!(**status, Outcome::Ready(_)),
        );
        drop(status);
        let owner = if !retire && terminal {
            Some(std::mem::replace(
                &mut state.entries[index].job,
                if render && published {
                    JobOwner::Published
                } else {
                    JobOwner::Cancelled
                },
            ))
        } else {
            None
        };
        // Release uncached captures and former cache obligations outside State;
        // the actual receiver/creation owners determine native result lifetime.
        if let Some(frame) = frame {
            frame.retire();
        }
        let closed = state.closed;
        drop(state);
        if closed {
            shared.available.notify_all();
        }
        // Cancelled queued roles may still own layouts. Release them outside
        // compiler bookkeeping, through their existing typed native owners.
        drop((entry, sources, evicted, outcome, owner));
        // Static prewarm reports its expected rejections in the session progress, and a draw
        // that needs a program the background could not create translates it itself.
        if let Some(error) = failed {
            log_program_failure(&error);
        }
        // Dropped creations publish a failure.
        match (creations, created) {
            (Some(creations), Some(Ok(native))) => creations.complete(&native),
            (Some(creations), Some(Err(error))) => creations.fail(&error),
            _ => {}
        }
    }
}
