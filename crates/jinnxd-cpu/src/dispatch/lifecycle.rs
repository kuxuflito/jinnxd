//! Shared translation ownership and bounded foreground memory borrowing.
use super::{
    function_table::NativeBindings,
    invalidation::{CaptureIndex, InvalidationLog, PublicationOrder, Since, coverage, overlaps},
    lookup::{Key, Unit, UnitTable, key_of},
    provider::*,
    queue::{BackgroundQueue, Job},
};
use crate::guest::{
    ExecutionMode, GuestEvent, GuestState, SemanticFault, SystemRegisterSource, SystemRegisters,
};
use indexmap::IndexMap;
use jinnxd_memory::{GuestMemory, GuestMemoryError};
use rustc_hash::{FxHashMap, FxHashSet};
use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock, Weak,
        atomic::{AtomicBool, Ordering},
    },
    thread::JoinHandle,
};

pub use super::control::ExecutionControl;
pub(crate) use super::control::{NATIVE_COUNTER, StorageOwner};
use crate::x86_64::compiler::link::ChainContext;
mod cache_activity;
mod persistence;
mod startup;
pub use cache_activity::CpuCacheActivity;
pub(super) use persistence::{Woken, WriterWake};
#[path = "precompile.rs"]
mod precompile;
#[expect(
    unsafe_code,
    reason = "raw admission invokes generated code under the native invocation protocol"
)]
mod raw;
#[path = "workers.rs"]
mod workers;
/// A guest context: the owner of its control's native storage, which holds the architecture
/// translated code runs on. Exclusive mutable access prevents two host threads from running one
/// context. Control can be retained independently for interrupt, step and stop requests.
pub struct ExecutionContext {
    control: Arc<ExecutionControl>,
}
/// The architecture of an `ExecutionContext` as its `state` field, so owners
/// read and write it as `context.state` while it lives in the control's
/// native storage.
#[repr(transparent)]
pub struct ArchitecturalState {
    pub state: GuestState,
}
impl ExecutionContext {
    /// A context on `control`, which no other live context owns.
    pub fn with_control(control: Arc<ExecutionControl>, state: GuestState) -> Self {
        assert!(control.claim(), "execution control already owns a context");
        let mut context = Self { control };
        context.state = state;
        context
    }
    pub(crate) fn control(&self) -> &Arc<ExecutionControl> {
        &self.control
    }
    /// The native storage generated code runs on.
    pub(crate) fn native(&self) -> *mut ChainContext {
        self.control.native()
    }
    /// Owned debugger/diagnostic view of the last stored architecture. Callers
    /// using raw native execution must first establish scheduler quiescence.
    pub fn architectural_state(&self) -> GuestState {
        let mut state = self.state.clone();
        state.registers.set_packed_mode(false);
        state
    }
    /// Write a debugger's edited output through the live context's flag format.
    pub fn set_architectural_state(&mut self, mut state: GuestState) {
        state
            .registers
            .set_packed_mode(self.state.registers.packed_mode());
        self.state = state;
    }
}
impl Drop for ExecutionContext {
    fn drop(&mut self) {
        self.control.release();
    }
}
#[expect(unsafe_code, reason = "the architecture lives in the native storage")]
impl std::ops::Deref for ExecutionContext {
    type Target = ArchitecturalState;
    fn deref(&self) -> &ArchitecturalState {
        // SAFETY: this context alone owns the control's native storage, whose
        // architecture a transparent `ArchitecturalState` wraps.
        unsafe { &*ChainContext::architecture(self.native()).cast::<ArchitecturalState>() }
    }
}
impl ExecutionContext {
    /// The control and the architecture, borrowed together.
    #[expect(unsafe_code, reason = "the architecture lives in the native storage")]
    fn parts(&mut self) -> (&ExecutionControl, &mut GuestState) {
        // SAFETY: as in `deref_mut`. The architecture lies inside the
        // control's `UnsafeCell` storage, which the shared control reference
        // does not freeze.
        let state = unsafe { &mut *ChainContext::architecture(self.native()) };
        (&self.control, state)
    }
}
#[expect(unsafe_code, reason = "the architecture lives in the native storage")]
impl std::ops::DerefMut for ExecutionContext {
    fn deref_mut(&mut self) -> &mut ArchitecturalState {
        // SAFETY: as in `deref`; `&mut self` excludes every other access.
        unsafe { &mut *ChainContext::architecture(self.native()).cast::<ArchitecturalState>() }
    }
}

#[derive(Debug)]
pub enum ExecutionExit {
    Stopped,
    Budget,
    Shutdown,
    /// A pending interrupt was acknowledged before claiming a step or acquiring code.
    /// The caller may stop the context or re-enter to continue execution.
    Interrupted,
    /// A host return was acknowledged at a dispatch boundary. Nothing
    /// guest-visible happened; the caller re-enters to continue execution.
    HostReturn,
    /// One instruction completed. Handle its event before the step notification. State PC is the
    /// resume address; there is no separate debugger PC. Interrupts raised during the step remain
    /// pending for the next dispatch boundary.
    StepComplete {
        event: Option<GuestEvent>,
    },
    Event(GuestEvent),
    MisalignedPc(u64),
    Fetch {
        address: u64,
        error: GuestMemoryError,
    },
    /// A semantic or tracking failure; the invocation cannot resume.
    Fault(SemanticFault),
    Compile(TranslationError),
}
#[derive(Debug)]
pub struct ExecutionOutcome {
    pub executed: u64,
    pub exit: ExecutionExit,
}

type CompiledJob = Option<(TranslationRequest, Arc<dyn ExecutableTranslation>, Stamp)>;

/// Recaptures after an overlapping invalidation before a compile gives up.
const COMPILE_RETRIES: usize = 3;
/// A baseline unit is promoted on entry 101: the previous count is compared with 100.
const PROMOTION_CALLS: u64 = 101;

enum Compiled {
    Published(Arc<Unit>),
    /// Compiled from code that an overlapping invalidation replaced; not cached.
    Stale(Arc<dyn ExecutableTranslation>),
}

/// Code for one execution: a published unit, or code that runs once without
/// being cached.
enum Acquired {
    Cached(Arc<Unit>),
    Once(Arc<dyn ExecutableTranslation>),
    /// A host function's entry, which the engine keeps for its own life.
    Resident(Arc<dyn ExecutableTranslation>),
}
impl std::ops::Deref for Acquired {
    type Target = dyn ExecutableTranslation;
    fn deref(&self) -> &Self::Target {
        match self {
            Self::Cached(unit) => &*unit.code,
            Self::Once(code) | Self::Resident(code) => &**code,
        }
    }
}

impl Acquired {
    fn release(self, shared: &Shared) {
        match self {
            Self::Once(code) => {
                if code.native_entry().is_some() {
                    shared.state.lock().unwrap().retained_code.push(code);
                }
            }
            Self::Cached(unit) => drop(unit),
            Self::Resident(code) => drop(code),
        }
    }
}

struct Reservation {
    token: u64,
    /// Latest baseline whose one-shot trigger was coalesced into this job.
    /// This does not keep a removed translation alive during compilation.
    promotion_owner: Option<Weak<Unit>>,
}

/// Bookkeeping behind the published units. Dispatch hits never lock it.
struct State {
    /// Published entries in publication order, for eviction.
    order: PublicationOrder,
    unit_index: CaptureIndex,
    /// Metadata leaves the writer lock before its last references are dropped.
    retired: Vec<Arc<Unit>>,
    /// Code loaded from native cells remains executable until the engine owner
    /// and its synchronous invocations and compilation workers have drained.
    retained_code: Vec<Arc<dyn ExecutableTranslation>>,
    /// Entries with a foreground compile in flight.
    compiling: FxHashSet<Key>,
    /// Reserved entries and the token of the job that owns each reservation.
    queued_baseline: FxHashMap<Key, Reservation>,
    queued_optimized: FxHashMap<Key, Reservation>,
    jobs: BackgroundQueue,
    static_ranges: Vec<std::ops::Range<u64>>,
    /// Executable text segments of the loaded images; the precompile pass
    /// seeds and accepts only addresses in them.
    text_ranges: Vec<std::ops::Range<u64>>,
    profile: IndexMap<u64, super::persistent::ProfileEntry>,
    /// Set when shutdown releases all translations; nothing is saved after.
    released: bool,
    invalidations: InvalidationLog,
    /// Bounds of the cached and queued captures. It only grows
    /// until an invalidation empties both; invalidations outside it
    /// skip overlap queries and queued-work cancellation.
    covered: Option<std::ops::Range<u64>>,
    next_token: u64,
    closed: bool,
    worker_failures: Vec<String>,
}
impl State {
    fn cover(&mut self, request: &TranslationRequest) {
        let range = coverage(request);
        self.covered = Some(match self.covered.take() {
            Some(covered) => covered.start.min(range.start)..covered.end.max(range.end),
            None => range,
        });
    }
    fn in_static_range(&self, address: u64) -> bool {
        self.static_ranges
            .iter()
            .any(|range| range.contains(&address))
    }
    fn insert_profile(&mut self, key: Key, entry: super::persistent::ProfileEntry) {
        self.profile.insert(key.0, entry);
    }
}
struct Shared {
    persistent_store: RwLock<Option<Arc<super::persistent::Store>>>,
    // Guest and compiler threads count translation work outside resident dispatch.
    cache_activity: OnceLock<cache_activity::Counters>,
    state: Mutex<State>,
    /// Written only while `state` is locked.
    table: UnitTable,
    native_bindings: NativeBindings,
    /// Controls of contexts that ran native code, zeroed together when the
    /// engine closes.
    controls: Mutex<Vec<Weak<ExecutionControl>>>,
    native_stub: Arc<crate::x86_64::compiler::link::NativeDispatchStub>,
    host_calls: super::host_calls::HostCalls,
    changed: Condvar,
    provider: Arc<dyn CompileProvider>,
    capacity: Option<usize>,
    memory: Arc<dyn GuestMemory + Send + Sync>,
    lookahead: bool,
    has_workers: bool,
}

impl Shared {
    /// Whether the persistent address index holds a unit.
    fn is_cached(&self, address: u64) -> bool {
        self.persistent_store
            .read()
            .unwrap()
            .as_ref()
            .is_some_and(|store| store.contains(address))
    }
    fn register_control(&self, control: &Arc<ExecutionControl>) {
        let mut active = self.controls.lock().unwrap();
        active.retain(|registered| registered.upgrade().is_some());
        let registered = Arc::downgrade(control);
        if !active.iter().any(|current| current.ptr_eq(&registered)) {
            active.push(registered);
        }
    }
    fn request_synchronization(&self) {
        self.controls.lock().unwrap().retain(|registered| {
            if let Some(control) = registered.upgrade() {
                control.request_synchronization();
                true
            } else {
                false
            }
        });
    }
}

#[derive(Clone, Debug)]
pub struct CpuOptions {
    pub guest_features: crate::guest::GuestFeatures,
    pub workers: usize,
    pub low_power: bool,
    /// None keeps every translation until invalidation or clear.
    pub cache_capacity: Option<usize>,
    pub lookahead_capacity: usize,
    pub translate_ahead: bool,
    pub hottest_promotion: bool,
    /// Set when the guest debugger is enabled: polls keep a precise context
    /// (`CompileProvider::debugging`).
    pub debugging: bool,
}
impl Default for CpuOptions {
    fn default() -> Self {
        let processors = std::thread::available_parallelism().map_or(1, usize::from);
        Self {
            guest_features: crate::guest::GuestFeatures::nx1(),
            workers: ((processors.saturating_sub(6)) / 3).clamp(1, 4),
            low_power: false,
            cache_capacity: None,
            lookahead_capacity: 8192,
            translate_ahead: false,
            hottest_promotion: true,
            debugging: false,
        }
    }
}

/// The instruction set a process runs, fixed by its creation flags. It selects
/// the process's code table: the A64 word table or the shared ARM/Thumb
/// halfword table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessArchitecture {
    Aarch64,
    Aarch32,
}
impl ProcessArchitecture {
    /// The architecture of a process whose code runs in `mode`.
    pub(crate) fn running(mode: ExecutionMode) -> Self {
        match mode {
            ExecutionMode::A64 => Self::Aarch64,
            ExecutionMode::Arm | ExecutionMode::Thumb => Self::Aarch32,
        }
    }
}

pub struct CpuEngine {
    memory: Arc<dyn GuestMemory + Send + Sync>,
    shared: Arc<Shared>,
    workers: Mutex<Vec<JoinHandle<()>>>,
    worker_priorities: Vec<bool>,
    worker_start: OnceLock<Result<(), (std::io::ErrorKind, String)>>,
    shutdown: AtomicBool,
    tail_saved: Mutex<Option<Result<(), (std::io::ErrorKind, String)>>>,
    persistence: Mutex<persistence::Persistence>,
    cache_info: Mutex<startup::CacheInfo>,
    first_execution: AtomicBool,
    precompile_requested: AtomicBool,
    cache_loaded: AtomicBool,
    load_state: super::load_state::DiskCacheLoadState,
    low_power: bool,
    startup_flush: Mutex<Option<JoinHandle<std::io::Result<()>>>>,
}

impl CpuEngine {
    /// Own the production native compiler, using the FP and SIMD feature paths
    /// detected on this host, and the translation workers.
    pub fn native(
        memory: Arc<dyn GuestMemory + Send + Sync>,
        architecture: ProcessArchitecture,
        options: CpuOptions,
    ) -> std::io::Result<Self> {
        let engine = Self::native_dormant(memory, architecture, options)?;
        engine.activate_workers()?;
        Ok(engine)
    }
    pub fn new(
        memory: Arc<dyn GuestMemory + Send + Sync>,
        provider: Arc<dyn CompileProvider>,
        architecture: ProcessArchitecture,
        options: CpuOptions,
    ) -> Self {
        Self::try_new(memory, provider, architecture, options).expect("CPU worker startup failed")
    }
    /// Fallible configuration/worker creation. Partial startup is closed, woken
    /// and joined before an error returns, releasing all retained memory.
    pub fn try_new(
        memory: Arc<dyn GuestMemory + Send + Sync>,
        provider: Arc<dyn CompileProvider>,
        architecture: ProcessArchitecture,
        options: CpuOptions,
    ) -> std::io::Result<Self> {
        let engine = Self::dormant(memory, provider, architecture, options)?;
        engine.activate_workers()?;
        Ok(engine)
    }
    /// Builds the production engine without starting its translation pool.
    /// The process activates it at guest admission.
    pub fn native_dormant(
        memory: Arc<dyn GuestMemory + Send + Sync>,
        architecture: ProcessArchitecture,
        options: CpuOptions,
    ) -> std::io::Result<Self> {
        Self::validate_capacities(&options)?;
        let storage = Arc::new(crate::x86_64::CodeStorage::new());
        let provider = crate::x86_64::compiler::OptimizingProvider::with_storage(
            crate::guest::SemanticOptions {
                guest_features: options.guest_features,
                ..crate::guest::SemanticOptions::host()
            },
            if options.debugging {
                crate::x86_64::compiler::Debugging::On
            } else {
                crate::x86_64::compiler::Debugging::Off
            },
            storage.clone(),
        )
        .map_err(std::io::Error::other)?;
        let stub = crate::x86_64::compiler::link::NativeDispatchStub::new_in(&storage)
            .map_err(std::io::Error::other)?;
        Self::dormant_with_stub(memory, Arc::new(provider), architecture, options, stub)
    }
    #[cfg(test)]
    fn start_with(
        memory: Arc<dyn GuestMemory + Send + Sync>,
        provider: Arc<dyn CompileProvider>,
        architecture: ProcessArchitecture,
        options: CpuOptions,
        spawn: impl FnMut(Arc<Shared>, usize) -> std::io::Result<JoinHandle<()>>,
    ) -> std::io::Result<Self> {
        let engine = Self::dormant(memory, provider, architecture, options)?;
        engine.activate_with(spawn)?;
        Ok(engine)
    }
    fn dormant(
        memory: Arc<dyn GuestMemory + Send + Sync>,
        provider: Arc<dyn CompileProvider>,
        architecture: ProcessArchitecture,
        options: CpuOptions,
    ) -> std::io::Result<Self> {
        Self::validate_capacities(&options)?;
        let native_stub = crate::x86_64::compiler::link::NativeDispatchStub::new()
            .map_err(std::io::Error::other)?;
        Self::dormant_with_stub(memory, provider, architecture, options, native_stub)
    }
    fn validate_capacities(options: &CpuOptions) -> std::io::Result<()> {
        if options.cache_capacity == Some(0) || options.lookahead_capacity == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "CPU cache and lookahead capacities must be nonzero",
            ));
        }
        Ok(())
    }
    fn dormant_with_stub(
        memory: Arc<dyn GuestMemory + Send + Sync>,
        provider: Arc<dyn CompileProvider>,
        architecture: ProcessArchitecture,
        options: CpuOptions,
        native_stub: crate::x86_64::compiler::link::NativeDispatchStub,
    ) -> std::io::Result<Self> {
        let processors = std::thread::available_parallelism().map_or(1, usize::from);
        let worker_priorities = workers::worker_priorities(processors, &options);
        let workers = worker_priorities.len();
        let capacity = options.cache_capacity;
        let queue_capacity = options.lookahead_capacity;
        let native_stub = Arc::new(native_stub);
        let native_bindings = NativeBindings::new(
            architecture,
            memory.native_view().is_some(),
            native_stub.clone(),
        )?;
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                retired: Vec::new(),
                retained_code: Vec::new(),
                order: PublicationOrder::default(),
                unit_index: CaptureIndex::default(),
                compiling: FxHashSet::default(),
                queued_baseline: FxHashMap::default(),
                queued_optimized: FxHashMap::default(),
                jobs: BackgroundQueue::new(queue_capacity, options.hottest_promotion),
                static_ranges: Vec::new(),
                text_ranges: Vec::new(),
                profile: IndexMap::new(),
                released: false,
                invalidations: InvalidationLog::new(),
                covered: None,
                next_token: 0,
                closed: false,
                worker_failures: Vec::new(),
            }),
            persistent_store: RwLock::new(None),
            cache_activity: OnceLock::new(),
            table: UnitTable::new(),
            native_bindings,
            controls: Mutex::new(Vec::new()),
            native_stub,
            host_calls: super::host_calls::HostCalls::new(),
            changed: Condvar::new(),
            provider,
            capacity,
            memory: memory.clone(),
            lookahead: options.translate_ahead,
            has_workers: workers > 0,
        });
        Ok(Self {
            memory,
            shared,
            workers: Mutex::new(Vec::new()),
            worker_priorities,
            worker_start: OnceLock::new(),
            shutdown: AtomicBool::new(false),
            tail_saved: Mutex::new(None),
            persistence: Mutex::default(),
            cache_info: Mutex::new(startup::CacheInfo::Unregistered),
            first_execution: AtomicBool::new(true),
            precompile_requested: AtomicBool::new(false),
            cache_loaded: AtomicBool::new(false),
            load_state: super::load_state::DiskCacheLoadState::new(),
            low_power: options.low_power,
            startup_flush: Mutex::new(None),
        })
    }
    /// Runs guest calls to the addresses of `functions` as those host functions. An engine binds
    /// the table of its process once.
    pub fn bind_host_functions(&self, functions: Arc<crate::guest::HostFunctions>) {
        self.shared.host_calls.bind(functions);
    }
    /// The entry of a host function registered at `pc`, or redirected there in `memory`.
    fn host_call(
        &self,
        memory: &dyn GuestMemory,
        pc: u64,
        mode: ExecutionMode,
    ) -> Option<Result<Arc<dyn ExecutableTranslation>, ExecutionExit>> {
        self.shared
            .host_calls
            .entry(pc, mode, &self.shared.native_bindings, memory)
    }
    /// Whether translation runs in debugging mode; the persistent cache stays off in this mode.
    pub fn debugging(&self) -> bool {
        self.shared.provider.debugging()
    }
    pub fn capture(
        &self,
        pc: u64,
        mode: ExecutionMode,
        max_instructions: u32,
    ) -> Result<CapturedRequest, ExecutionExit> {
        self.capture_from(&*self.memory, pc, mode, max_instructions)
    }
    fn capture_from(
        &self,
        memory: &dyn GuestMemory,
        pc: u64,
        mode: ExecutionMode,
        max_instructions: u32,
    ) -> Result<CapturedRequest, ExecutionExit> {
        let captured = self
            .shared
            .provider
            .capture_for_tier(
                memory,
                pc,
                mode,
                max_instructions,
                CompilationTier::Baseline,
            )
            .map_err(capture_exit)?;
        if !valid_capture_limit(
            captured.request.instruction_count,
            CompilationTier::Baseline,
        ) || !valid_capture(
            &*self.shared.provider,
            &captured.request,
            pc,
            mode,
            max_instructions,
        ) {
            return Err(ExecutionExit::Compile(TranslationError(
                "provider returned invalid capture".into(),
            )));
        }
        Ok(captured)
    }
    fn capture_stamped(
        &self,
        memory: &dyn GuestMemory,
        pc: u64,
        mode: ExecutionMode,
        max_instructions: u32,
    ) -> Result<(CapturedRequest, Stamp), ExecutionExit> {
        let stamp = Stamp::take(&self.shared);
        Ok((
            self.capture_from(memory, pc, mode, max_instructions)?,
            stamp,
        ))
    }
    pub fn run(
        &self,
        context: &mut ExecutionContext,
        budget: u64,
        system: SystemRegisters,
    ) -> ExecutionOutcome {
        self.run_with_inputs(
            context,
            &*self.memory,
            budget,
            super::common::SystemInputs::Snapshot(system),
        )
    }
    /// The source is caller owned and borrowed only until bounded dispatch returns.
    pub fn run_with_system_source(
        &self,
        context: &mut ExecutionContext,
        budget: u64,
        system: &dyn SystemRegisterSource,
    ) -> ExecutionOutcome {
        self.run_with_inputs(
            context,
            &*self.memory,
            budget,
            super::common::SystemInputs::Live(system),
        )
    }
    /// Borrow a checked view of this engine's memory for the whole invocation.
    /// Capture, lookahead and execution use this view.
    /// Background workers retain their owned facade; no view is stored in code
    /// or queued jobs. Drop the view before handling events or joining workers.
    pub fn run_with_memory(
        &self,
        context: &mut ExecutionContext,
        memory: &dyn GuestMemory,
        budget: u64,
        system: SystemRegisters,
    ) -> ExecutionOutcome {
        self.run_with_inputs(
            context,
            memory,
            budget,
            super::common::SystemInputs::Snapshot(system),
        )
    }

    fn run_with_inputs(
        &self,
        context: &mut ExecutionContext,
        memory: &dyn GuestMemory,
        budget: u64,
        system: super::common::SystemInputs<'_>,
    ) -> ExecutionOutcome {
        let (control, state) = context.parts();
        let mut runtime = EngineRuntime {
            engine: self,
            control,
        };
        super::common::run(&mut runtime, memory, state, budget, system)
    }
    /// Cold acquisition trusts cached code until invalidation and takes one
    /// ownership-table shard read lock. Native transfers bypass this lookup.
    /// Fallback lookahead also takes the state lock on its first dispatch.
    fn published(
        &self,
        memory: &dyn GuestMemory,
        pc: u64,
        mode: ExecutionMode,
    ) -> Option<Arc<Unit>> {
        let unit = self.shared.table.get(&(pc, mode))?;
        self.speculated(memory, &unit);
        Some(unit)
    }
    /// First use publishes the current native pointer only after its cold
    /// profiling and lookahead admission work has been claimed.
    fn speculated(&self, memory: &dyn GuestMemory, unit: &Arc<Unit>) {
        if !unit.metadata.speculative() && !unit.metadata.unprofiled() {
            return;
        }
        let mut state = self.shared.state.lock().unwrap();
        if !self.shared.table.is_published(unit) {
            return;
        }
        let lookahead = unit.metadata.take_speculative();
        if unit.metadata.take_unprofiled() {
            record_profile_current(&self.shared, &mut state, unit);
        }
        if let Some(entry) = unit.code.native_entry()
            && self.shared.native_bindings.is_valid(unit.request.entry)
        {
            let cell = self
                .shared
                .native_bindings
                .cell(unit.request.entry)
                .expect("published native cell remains materialized");
            cell.store(entry.code() as usize);
        }
        drop(state);
        if lookahead {
            queue_successors(&self.shared, memory, &unit.request, &*unit.code, 0, false);
        }
    }
    /// Captures, compiles and publishes the unit at `pc` with the unit limit,
    /// whatever budget remains.
    fn translate(
        &self,
        memory: &dyn GuestMemory,
        pc: u64,
        mode: ExecutionMode,
    ) -> Result<Acquired, ExecutionExit> {
        if let Some(unit) = self.try_install(pc, mode) {
            return Ok(Acquired::Cached(unit));
        }
        let _miss = self
            .shared
            .cache_activity
            .get()
            .map(cache_activity::Counters::begin_miss);
        let mut retries = 0;
        loop {
            let (captured, stamp) =
                self.capture_stamped(memory, pc, mode, capture_limit(CompilationTier::Baseline))?;
            match self.translation(memory, captured, stamp)? {
                Compiled::Published(unit) => return Ok(Acquired::Cached(unit)),
                // The fetch preceded the invalidation, so this one execution may
                // still run the old code; it is never cached.
                Compiled::Stale(code) if retries == COMPILE_RETRIES => {
                    return Ok(Acquired::Once(code));
                }
                Compiled::Stale(_) => retries += 1,
            }
        }
    }
    /// Compiles one instruction for host stepping without publishing a unit.
    /// The caller counts completed entries outside generated code.
    fn tail(
        &self,
        memory: &dyn GuestMemory,
        pc: u64,
        mode: ExecutionMode,
        bound: u32,
    ) -> Result<Acquired, ExecutionExit> {
        assert_eq!(bound, 1, "single-instruction capture");
        if let Some(code) = self.host_call(memory, pc, mode) {
            return code.map(Acquired::Resident);
        }
        let provider = &*self.shared.provider;
        let request = capture_instruction(memory, pc, mode, provider.compatibility())
            .map_err(capture_exit)?;
        if !valid_capture(provider, &request, pc, mode, 1) {
            return Err(ExecutionExit::Compile(TranslationError(
                "invalid single-instruction capture".into(),
            )));
        }
        let code = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            provider.compile_prefix(&request, CompilationTier::Baseline)
        }))
        .unwrap_or_else(|_| {
            Err(TranslationError(
                "compiler panicked before prefix execution".into(),
            ))
        })
        .map_err(ExecutionExit::Compile)?;
        if code.fixed_length().is_some_and(|length| length > bound) {
            Acquired::Once(code).release(&self.shared);
            return Err(ExecutionExit::Compile(TranslationError(
                "provider compiled more instructions than the capture limit".into(),
            )));
        }
        Ok(Acquired::Once(code))
    }
    /// Compiles a capture taken at `stamp` and publishes it unless an overlapping invalidation
    /// replaced the code or one of its stores was noticed since.
    fn translation(
        &self,
        memory: &dyn GuestMemory,
        captured: CapturedRequest,
        stamp: Stamp,
    ) -> Result<Compiled, ExecutionExit> {
        let key = key_of(&captured.request);
        {
            let mut state = self.shared.state.lock().unwrap();
            loop {
                if state.closed {
                    return Err(ExecutionExit::Shutdown);
                }
                if let Some(unit) = self.shared.table.get(&key) {
                    drop(state);
                    self.speculated(memory, &unit);
                    return Ok(Compiled::Published(unit));
                }
                if !state.compiling.contains(&key) {
                    break;
                }
                state = self.shared.changed.wait(state).unwrap();
            }
            state.compiling.insert(key);
        }
        if let Some(activity) = self.shared.cache_activity.get() {
            activity.demand_compiles.fetch_add(1, Ordering::Relaxed);
        }
        let compiled = compile(
            &self.shared,
            &captured,
            CompilationTier::Baseline,
            CompileOrigin::Demand,
        );
        let request = captured.request;
        let (mut state, current) = match &compiled {
            Ok(_) => check_current(&self.shared, memory, &request, stamp.invalidations),
            Err(_) => (self.shared.state.lock().unwrap(), false),
        };
        state.compiling.remove(&key);
        self.shared.changed.notify_all();
        if state.closed {
            return Err(ExecutionExit::Shutdown);
        }
        let code = compiled.map_err(ExecutionExit::Compile)?;
        if !current || !code.call_flags().admitted() {
            return Ok(Compiled::Stale(code));
        }
        // A background job may have published this entry during the compile.
        let (unit, lost) = match self.shared.table.get(&key) {
            Some(winner) => {
                winner.metadata.set_speculative(false);
                (winner, Some(code))
            }
            None => {
                let owner = code.clone();
                let published = match publish(
                    &self.shared,
                    &mut state,
                    request,
                    code,
                    CompilationTier::Baseline,
                    false,
                    stamp.notices,
                ) {
                    Ok(unit) => unit,
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                        return Ok(Compiled::Stale(owner));
                    }
                    Err(error) => {
                        return Err(ExecutionExit::Compile(TranslationError(format!(
                            "native cell: {error}"
                        ))));
                    }
                };
                (published, None)
            }
        };
        let store = if lost.is_none() {
            state.store_for_save(&self.shared, &unit)
        } else {
            None
        };
        let retired = std::mem::take(&mut state.retired);
        drop(state);
        persistence::persist_unit(store, &unit);
        retire_units(&self.shared, retired);
        drop(lost);
        queue_successors(&self.shared, memory, &unit.request, &*unit.code, 0, false);
        Ok(Compiled::Published(unit))
    }
    fn promote_native(&self, address: u64, mode: ExecutionMode) {
        let mut state = self.shared.state.lock().unwrap();
        let Some(unit) = self.shared.table.get(&(address, mode)) else {
            return;
        };
        if self.shared.has_workers && unit.tier == CompilationTier::Baseline {
            enqueue(
                &self.shared,
                &mut state,
                key_of(&unit.request),
                CompilationTier::Optimized,
                0,
            );
        }
    }
    /// Removes translations that overlap the range and cancels queued work for
    /// it. Replaced native code remains owned until engine teardown; compiles
    /// in flight check the invalidation log before they publish.
    pub fn invalidate(&self, address: u64, size: u64) {
        invalidate(&self.shared, address, size);
    }
    /// A handle that invalidates this engine's translations without keeping
    /// the engine alive.
    pub fn invalidator(&self) -> TranslationInvalidator {
        TranslationInvalidator(Arc::downgrade(&self.shared))
    }
    pub fn profile(&self) -> Vec<super::persistent::ProfileEntry> {
        self.shared
            .state
            .lock()
            .unwrap()
            .profile
            .values()
            .copied()
            .collect()
    }
    pub fn prepare_code_range(&self, address: u64, size: u64) -> Result<(), TranslationError> {
        let end = address
            .checked_add(size)
            .ok_or_else(|| TranslationError("static code range overflow".into()))?;
        let mut state = self.shared.state.lock().unwrap();
        // Units published before their range was registered are profiled at
        // their next dispatch.
        self.shared.table.for_each(|unit| {
            if (address..end).contains(&unit.request.entry) {
                unit.metadata.set_unprofiled(true);
            }
        });
        state.static_ranges.push(address..end);
        Ok(())
    }
    /// Records one image's executable text segment, so the precompile pass and
    /// the call-boundary prescan treat only real code as instructions. Call for
    /// every image before the first guest execution.
    pub fn register_text_range(&self, address: u64, size: u64) {
        if size != 0 {
            self.shared
                .state
                .lock()
                .unwrap()
                .text_ranges
                .push(address..address.wrapping_add(size));
        }
        super::call_flags::session().register_text_range(address, size);
    }
    /// Background failures remain observable; foreground execution can still
    /// compile a baseline block and shutdown always joins every worker.
    pub fn worker_failures(&self) -> Vec<String> {
        self.shared.state.lock().unwrap().worker_failures.clone()
    }
    pub fn cached_count(&self) -> usize {
        self.shared.table.len()
    }
    fn stop_workers(&self) {
        self.close_worker_admission();
        // Serialize concurrent shutdown callers through the joins. Workers never
        // lock this owner; do not hold the shared cache lock while joining.
        let mut workers = self.workers.lock().unwrap();
        for worker in workers.drain(..) {
            if worker.join().is_err() {
                self.shared
                    .state
                    .lock()
                    .unwrap()
                    .worker_failures
                    .push("translation worker panicked".into());
            }
        }
    }
    pub fn shutdown(&self) {
        self.stop_compaction();
        self.stop_workers();
        // Store disposal waits for an active writer before closing its read handle.
        if let Some(store) = self.shared.persistent_store.write().unwrap().take() {
            store.close();
            if let Some(activity) = self.shared.cache_activity.get() {
                activity.record_store(&store);
            }
        }
        let retired = {
            let mut state = self.shared.state.lock().unwrap();
            state.order.clear();
            state.unit_index.clear();
            state.released = true;
            let mut retired = std::mem::take(&mut state.retired);
            for unit in self.shared.table.drain() {
                reset_native(&self.shared, unit.request.entry);
                if unit.code.native_entry().is_some() {
                    state.retained_code.push(unit.code.clone());
                }
                retired.push(unit);
            }
            retired
        };
        retire_units(&self.shared, retired);
    }
    /// Flushes pending native records and saves the separate profile snapshot.
    pub fn flush_persistent_state(&self) -> std::io::Result<()> {
        self.flush_stores(persistence::Trigger::Tick)
    }
    /// Joins translation workers before appending the stable cache/profile tail.
    /// Session configuration supplies cache ownership and enablement. Code is
    /// released even when a save fails; valid on-disk records are kept.
    pub fn shutdown_and_save(&self) -> std::io::Result<()> {
        let mut saved = self.tail_saved.lock().unwrap();
        if let Some(result) = &*saved {
            return result
                .clone()
                .map_err(|(kind, message)| std::io::Error::new(kind, message));
        }
        self.stop_compaction();
        self.stop_workers();
        let result = self.flush_stores(persistence::Trigger::Shutdown);
        self.shutdown();
        *saved = Some(
            result
                .as_ref()
                .map(|_| ())
                .map_err(|error| (error.kind(), error.to_string())),
        );
        result
    }
}
impl Drop for CpuEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}
/// The caller has checked current publication while holding the state lock.
fn record_profile_current(shared: &Shared, state: &mut State, unit: &Unit) {
    let key = key_of(&unit.request);
    // A retained baseline cannot replace a published optimized capture.
    if state.profile.get(&key.0).is_some_and(|entry| {
        entry.tier == CompilationTier::Optimized && unit.tier == CompilationTier::Baseline
            || entry.tier == unit.tier && entry.mode == unit.request.mode
    }) {
        return;
    }
    state.set_profile(
        shared,
        key,
        super::persistent::ProfileEntry {
            address: unit.request.entry,
            mode: unit.request.mode,
            tier: unit.tier,
            blacklisted: false,
        },
    );
}

/// Publishes `code` for its entry, replacing the unit there. The caller holds
/// the state lock and has checked the invalidation log. `notices` is the noticed stores'
/// generation the code was compiled against: a store of the unit noticed after it keeps the
/// code from being published, as its plain form would fault on every write to a notice page.
/// Every publication passes here, so no path publishes a plain form of a noticed store.
fn publish(
    shared: &Shared,
    state: &mut State,
    request: TranslationRequest,
    code: Arc<dyn ExecutableTranslation>,
    tier: CompilationTier,
    speculative: bool,
    notices: u64,
) -> std::io::Result<Arc<Unit>> {
    if !code.call_flags().admitted() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "call-boundary proof changed before native publication",
        ));
    }
    if shared
        .native_bindings
        .noticed_after(coverage(&request), notices)
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "a store of the unit was noticed after its compile",
        ));
    }
    let key = key_of(&request);
    // Materialize before changing ownership. A failed allocation
    // leaves the previous translation and its native cell unchanged.
    let cell = shared
        .native_bindings
        .is_valid(key.0)
        .then(|| shared.native_bindings.cell(key.0))
        .transpose()?;
    state.cover(&request);
    let unprofiled = state.in_static_range(request.entry);
    let unit = Arc::new(Unit::new(request, code, tier, speculative, unprofiled));
    let replaced = shared.table.insert(unit.clone());
    if let Some(old) = &replaced {
        let old_key = key_of(&old.request);
        state.unit_index.remove(old_key, old.request.coverage_start);
        state.order.replace_key(old_key, key);
        if old.code.native_entry().is_some() {
            state.retained_code.push(old.code.clone());
        }
    }
    state.unit_index.insert(key, coverage(&unit.request));
    if let Some(cell) = cell {
        let code = if !speculative && !unprofiled {
            unit.code.native_entry().map(|entry| entry.code() as usize)
        } else {
            None
        };
        // Both current and replaced code have an owner before native readers
        // can observe this release store. First-use work keeps the resolving cell.
        cell.store(code.unwrap_or(shared.native_stub.resolver_pointer() as usize));
    }
    if let Some(replaced) = replaced {
        state.retired.push(replaced);
        return Ok(unit);
    }
    state.order.push_back(key);
    while shared
        .capacity
        .is_some_and(|capacity| shared.table.len() > capacity)
        && let Some(oldest) = state.order.pop_front()
    {
        if let Some(retired) = remove_published(shared, state, oldest) {
            state.retired.push(retired);
        }
    }
    Ok(unit)
}
fn reset_native(shared: &Shared, address: u64) {
    if shared.native_bindings.is_valid(address) {
        // Every published valid entry materializes its cell before publication.
        // Its table and private backing remain owned by the same shared engine.
        let cell = shared
            .native_bindings
            .cell(address)
            .expect("published native cell remains materialized");
        cell.store(shared.native_stub.resolver_pointer() as usize);
    }
}
fn remove_published(shared: &Shared, state: &mut State, key: Key) -> Option<Arc<Unit>> {
    let unit = shared.table.remove(&key)?;
    let published_key = key_of(&unit.request);
    state
        .unit_index
        .remove(published_key, unit.request.coverage_start);
    state.order.remove(&published_key);
    reset_native(shared, published_key.0);
    if unit.code.native_entry().is_some() {
        state.retained_code.push(unit.code.clone());
    }
    Some(unit)
}
fn retire_units(_shared: &Shared, retired: Vec<Arc<Unit>>) {
    drop(retired);
}

fn worker(shared: Arc<Shared>) {
    loop {
        let job = {
            let mut state = shared.state.lock().unwrap();
            while state.jobs.is_empty() && !state.closed {
                state = shared.changed.wait(state).unwrap();
            }
            if state.closed {
                return;
            }
            state
                .jobs
                .pop(std::time::Instant::now(), |key| {
                    shared.table.hits(key).unwrap_or(PROMOTION_CALLS - 1)
                })
                .unwrap()
        };
        let (mut state, result) = compile_job(&shared, &job);
        let key = job.key;
        let reservation = release_reservation(&mut state, &key, job.tier, job.token);
        if let Err(error) = &result {
            state
                .worker_failures
                .push(format!("{:#x} {:?}: {error}", key.0, job.tier));
        }
        // Background baseline code never replaces or shadows a translation the
        // foreground or a promotion already published at its entry.
        let optimized = job.tier == CompilationTier::Optimized;
        let eligible = optimized || !shared.table.contains(&key);
        let published = match result {
            Ok(Some((request, code, stamp))) if !state.closed && eligible => {
                // A promotion replaces the baseline unit even when it captured
                // more code than the baseline did.
                let published = publish(
                    &shared,
                    &mut state,
                    request,
                    code,
                    job.tier,
                    !optimized,
                    stamp.notices,
                );
                let unit = match published {
                    Ok(unit) => unit,
                    Err(error) => {
                        if error.kind() != std::io::ErrorKind::Interrupted {
                            state.worker_failures.push(format!("native cell: {error}"));
                        }
                        rearm_promotion(&shared, reservation);
                        shared.changed.notify_all();
                        continue;
                    }
                };
                if optimized && state.in_static_range(key.0) {
                    state.set_profile(
                        &shared,
                        key,
                        super::persistent::ProfileEntry {
                            address: unit.request.entry,
                            mode: unit.request.mode,
                            tier: job.tier,
                            blacklisted: false,
                        },
                    );
                }
                Some(unit)
            }
            _ => {
                rearm_promotion(&shared, reservation);
                None
            }
        };
        let store = published
            .as_ref()
            .and_then(|unit| state.store_for_save(&shared, unit));
        shared.changed.notify_all();
        let retired = std::mem::take(&mut state.retired);
        drop(state);
        if let Some(unit) = &published {
            persistence::persist_unit(store, unit);
        }
        retire_units(&shared, retired);
        if job.tier == CompilationTier::Baseline
            && job.depth == 0
            && let Some(unit) = published
        {
            queue_successors(
                &shared,
                &*shared.memory,
                &unit.request,
                &*unit.code,
                1,
                true,
            );
        }
    }
}
/// Captures, decodes and compiles a background promotion or lookahead job on the worker and returns
/// its result with the state locked. A capture that an overlapping invalidation replaced is
/// captured again, up to the retry limit; `Ok(None)` means nothing may be published.
fn compile_job<'a>(
    shared: &'a Shared,
    job: &Job,
) -> (MutexGuard<'a, State>, Result<CompiledJob, TranslationError>) {
    let (entry, mode) = job.key;
    let lookahead = job.tier == CompilationTier::Baseline;
    // Lookahead skips an entry translated since it was queued.
    if lookahead && shared.table.contains(&job.key) {
        return (shared.state.lock().unwrap(), Ok(None));
    }
    for attempt in 0..=COMPILE_RETRIES {
        // `Err(None)`: the code is gone. Lookahead gives up on unmapped code, and a recapture after
        // an invalidation finds it gone.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let stamp = Stamp::take(shared);
            let captured = shared
                .provider
                .capture_for_tier(
                    &*shared.memory,
                    entry,
                    mode,
                    capture_limit(job.tier),
                    job.tier,
                )
                .map_err(|error| match error {
                    CaptureError::Fetch { address, .. }
                        if attempt != 0 || lookahead && address == entry =>
                    {
                        None
                    }
                    error => Some(TranslationError(format!("capture failed: {error}"))),
                })?;
            if !valid_capture(
                &*shared.provider,
                &captured.request,
                entry,
                mode,
                capture_limit(job.tier),
            ) {
                return Err(Some(TranslationError(
                    "provider returned invalid tier capture".into(),
                )));
            }
            if let Some(activity) = shared.cache_activity.get() {
                let counter = if lookahead {
                    &activity.lookahead_compiles
                } else {
                    &activity.tier_promotions
                };
                counter.fetch_add(1, Ordering::Relaxed);
            }
            let code = compile(shared, &captured, job.tier, CompileOrigin::Demand).map_err(Some)?;
            Ok((captured.request, stamp, code))
        }))
        .unwrap_or_else(|_| {
            Err(Some(TranslationError(
                "compiler capture panicked before publication".into(),
            )))
        });
        let (request, stamp, code) = match result {
            Ok(compiled) => compiled,
            Err(None) => break,
            Err(Some(error)) => return (shared.state.lock().unwrap(), Err(error)),
        };
        let (state, current) =
            check_current(shared, &*shared.memory, &request, stamp.invalidations);
        if current && code.call_flags().admitted() {
            return (state, Ok(Some((request, code, stamp))));
        }
        let stop = state.closed;
        drop(state);
        drop(code);
        if stop {
            break;
        }
    }
    (shared.state.lock().unwrap(), Ok(None))
}
/// Where a capture and its compile began: the invalidation log's sequence and the noticed
/// stores' generation, both taken before the capture reads guest memory and the compile reads
/// the noticed stores.
#[derive(Clone, Copy)]
struct Stamp {
    invalidations: u64,
    notices: u64,
}
impl Stamp {
    fn take(shared: &Shared) -> Self {
        let notices = shared.native_bindings.notice_generation();
        let invalidations = shared.state.lock().unwrap().invalidations.sequence();
        Self {
            invalidations,
            notices,
        }
    }
}
/// Locks the state and reports whether `request`, captured when the
/// invalidation log stood at `sequence`, may be published. When the log has
/// dropped entries newer than the capture, the captured bytes are compared
/// with memory instead, so a stream of unrelated invalidations cannot starve
/// a compile.
fn check_current<'a>(
    shared: &'a Shared,
    memory: &dyn GuestMemory,
    request: &TranslationRequest,
    mut sequence: u64,
) -> (MutexGuard<'a, State>, bool) {
    let coverage = coverage(request);
    let mut compared = false;
    loop {
        let state = shared.state.lock().unwrap();
        match state.invalidations.since(sequence, &coverage) {
            Since::Unchanged => return (state, true),
            Since::Unknown if !compared => {
                sequence = state.invalidations.sequence();
                drop(state);
                if !matches!(capture_matches(memory, request), Ok(true)) {
                    return (shared.state.lock().unwrap(), false);
                }
                compared = true;
            }
            Since::Overlapped | Since::Unknown => return (state, false),
        }
    }
}
/// Remove active table ownership and reset native cells, retaining executable
/// allocations for suspended callers and threads already inside generated code.
fn retire_call_flags(shared: &Shared) {
    let mut state = shared.state.lock().unwrap();
    let mut keys = Vec::new();
    shared.table.for_each(|unit| {
        if unit.code.call_flags().tagged() {
            keys.push(key_of(&unit.request));
        }
    });
    let retired: Vec<_> = keys
        .into_iter()
        .filter_map(|key| remove_published(shared, &mut state, key))
        .collect();
    drop(state);
    retire_units(shared, retired);
}
fn invalidate(shared: &Shared, address: u64, size: u64) {
    if size == 0 {
        return;
    }
    if super::call_flags::session().drop_coverage(&*shared.memory, address, size) {
        retire_call_flags(shared);
    }
    let range = address..address.saturating_add(size);
    shared.host_calls.invalidate(
        &range,
        &shared.native_bindings,
        shared.native_stub.resolver_pointer() as usize,
    );
    shared.native_bindings.forget_noticed_stores(range.clone());
    retire_range(shared, range);
}
/// The bytes of the longest guest instruction.
const INSTRUCTION_BYTES: u64 = 4;
/// Gives the store at `pc` the noticed store form: it faulted on a write-notice page, so the
/// translations that contain it are retired and recompiled. Translations of the form are not
/// saved, so the saved translations that contain it are dropped too.
fn notice_store(shared: &Shared, pc: u64) {
    if shared.native_bindings.notice_store(pc) {
        retire_range(shared, pc..pc.saturating_add(INSTRUCTION_BYTES));
    }
}
/// Retires the translations and the saved translations overlapping `range` and cancels queued
/// work for it; compiles in flight see the range in the invalidation log.
fn retire_range(shared: &Shared, range: std::ops::Range<u64>) {
    let mut state = shared.state.lock().unwrap();
    state.invalidations.record(range.clone());
    if let Some(store) = shared.persistent_store.read().unwrap().as_ref() {
        store.remove_range(range.start, range.end - range.start);
    }
    // Most unmaps (heap, stacks, TLS, IPC buffers) are far from any code.
    if !state
        .covered
        .as_ref()
        .is_some_and(|covered| overlaps(covered, &range))
    {
        return;
    }
    let removed = state.unit_index.overlapping(&range);
    let retired: Vec<_> = removed
        .iter()
        .filter_map(|key| remove_published(shared, &mut state, *key))
        .collect();
    // A queued job may be translating code in the range, so both lanes are dropped and each dropped
    // promotion is rearmed.
    if !removed.is_empty() {
        for job in state.jobs.drain() {
            let reservation = release_reservation(&mut state, &job.key, job.tier, job.token);
            rearm_promotion(shared, reservation);
        }
    }
    if shared.table.is_empty() {
        state.covered = None;
    }
    shared.changed.notify_all();
    drop(state);
    retire_units(shared, retired);
}
/// Invalidates one engine's translations for the owner of the guest mappings
/// it executes, without keeping the engine alive.
#[derive(Clone)]
pub struct TranslationInvalidator(Weak<Shared>);
impl TranslationInvalidator {
    pub fn invalidate(&self, address: u64, size: u64) {
        if let Some(shared) = self.0.upgrade() {
            invalidate(&shared, address, size);
        }
    }
}
fn capture_exit(error: CaptureError) -> ExecutionExit {
    match error {
        CaptureError::MisalignedPc(pc) => ExecutionExit::MisalignedPc(pc),
        CaptureError::Fetch { address, error } => ExecutionExit::Fetch { address, error },
        error @ (CaptureError::Decode(_)
        | CaptureError::Changed
        | CaptureError::InvalidLimit(_)) => {
            ExecutionExit::Compile(TranslationError(error.to_string()))
        }
    }
}
fn valid_capture(
    provider: &dyn CompileProvider,
    request: &TranslationRequest,
    entry: u64,
    mode: ExecutionMode,
    maximum: u32,
) -> bool {
    request.entry == entry
        && request.mode == mode
        && request.instruction_count != 0
        && request.instruction_count <= maximum
        && !request.bytes.is_empty()
        && request.coverage_start <= entry
        && request
            .coverage_start
            .checked_add(request.bytes.len() as u64)
            .is_some_and(|end| entry < end)
        && request.compatibility == provider.compatibility()
}
fn compile(
    shared: &Shared,
    captured: &CapturedRequest,
    tier: CompilationTier,
    origin: CompileOrigin,
) -> Result<Arc<dyn ExecutableTranslation>, TranslationError> {
    if shared
        .provider
        .prepare_call_flags(&*shared.memory, captured)
    {
        retire_call_flags(shared);
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        shared
            .provider
            .compile_bound(captured, tier, &shared.native_bindings, origin)
    }))
    .unwrap_or_else(|_| {
        Err(TranslationError(
            "compiler panicked before publication".into(),
        ))
    })
    .map_err(|error| {
        let entry = captured.request.entry;
        let mode = match captured.request.mode {
            ExecutionMode::A64 => "A64",
            ExecutionMode::Arm => "A32 ARM",
            ExecutionMode::Thumb => "A32 Thumb",
        };
        TranslationError(format!(
            "guest compilation at PC 0x{entry:016x} ({mode}): {error}"
        ))
    })
}
fn reservations(state: &mut State, tier: CompilationTier) -> &mut FxHashMap<Key, Reservation> {
    match tier {
        CompilationTier::Baseline => &mut state.queued_baseline,
        CompilationTier::Optimized => &mut state.queued_optimized,
    }
}
fn release_reservation(
    state: &mut State,
    key: &Key,
    tier: CompilationTier,
    token: u64,
) -> Option<Reservation> {
    let pending = reservations(state, tier);
    if pending
        .get(key)
        .is_some_and(|reservation| reservation.token == token)
    {
        pending.remove(key)
    } else {
        None
    }
}
/// The caller holds the state lock, serializing this check with publication.
fn rearm_promotion(shared: &Shared, reservation: Option<Reservation>) {
    // Retry only after fresh guest entries on the baseline whose trigger was
    // consumed. A replacement that never requested promotion keeps its heat.
    if let Some(unit) = reservation
        .and_then(|reservation| reservation.promotion_owner)
        .and_then(|owner| owner.upgrade())
        && shared.table.is_published(&unit)
        && !unit.code.reset_native_call_count()
    {
        unit.metadata.hits.store(0, Ordering::Relaxed);
    }
}
fn reserve(
    state: &mut State,
    key: Key,
    tier: CompilationTier,
    promotion_owner: Option<Weak<Unit>>,
) -> u64 {
    let token = state.next_token;
    state.next_token += 1;
    reservations(state, tier).insert(
        key,
        Reservation {
            token,
            promotion_owner,
        },
    );
    token
}
fn enqueue(shared: &Shared, state: &mut State, key: Key, tier: CompilationTier, depth: u8) {
    // Lookahead deduplicates against both lanes. The one-shot promotion deliberately ignores
    // baseline lookahead so its request cannot be lost.
    if !shared.has_workers
        || state.closed
        || (tier == CompilationTier::Baseline && state.queued_optimized.contains_key(&key))
    {
        return;
    }
    let promotion_owner = (tier == CompilationTier::Optimized)
        .then(|| shared.table.get(&key))
        .flatten()
        .filter(|unit| unit.tier == CompilationTier::Baseline)
        .map(|unit| Arc::downgrade(&unit));
    if let Some(reservation) = reservations(state, tier).get_mut(&key) {
        // The existing compile also serves this trigger. If it fails, rearm
        // the baseline that actually requested promotion, even if it replaced
        // the original requester while the job was running.
        if promotion_owner.is_some() {
            reservation.promotion_owner = promotion_owner;
        }
        return;
    }
    let token = reserve(state, key, tier, promotion_owner);
    if let Some(dropped) = state.jobs.push(Job {
        key,
        token,
        tier,
        depth,
    }) {
        release_reservation(state, &dropped.key, dropped.tier, dropped.token);
    }
    shared.changed.notify_all();
}
/// Queues the successors that are mapped, in the static code range, neither translated nor cached,
/// as lookahead jobs.
fn queue_successors(
    shared: &Shared,
    memory: &dyn GuestMemory,
    request: &TranslationRequest,
    code: &dyn ExecutableTranslation,
    depth: u8,
    continuations_only: bool,
) {
    if !shared.lookahead || !shared.has_workers {
        return;
    }
    for successor in code.successors() {
        let key = (successor.address, request.mode);
        // Lookahead admits only word-aligned successors, in every mode; a Thumb
        // successor on a halfword boundary is translated on demand instead.
        if continuations_only && successor.kind != SuccessorKind::Continuation
            || !successor.address.is_multiple_of(4)
            || memory.fetch_word(successor.address).is_err()
            || shared.table.contains(&key)
            || shared.is_cached(successor.address)
        {
            continue;
        }
        let mut state = shared.state.lock().unwrap();
        if state.in_static_range(successor.address) {
            enqueue(shared, &mut state, key, CompilationTier::Baseline, depth);
        }
    }
}

struct EngineRuntime<'a> {
    engine: &'a CpuEngine,
    control: &'a ExecutionControl,
}
impl super::common::Runtime for EngineRuntime<'_> {
    type Unit = Acquired;
    fn native_memory(
        &self,
        _memory: &dyn GuestMemory,
    ) -> Result<Option<jinnxd_memory::NativeMemoryView>, TranslationError> {
        Ok(None)
    }
    fn is_shutdown(&self) -> bool {
        self.engine.shutdown.load(Ordering::Acquire)
    }
    fn is_stopped(&self) -> bool {
        self.control.is_stopped()
    }
    fn take_control(&self) -> super::control::ControlAction {
        self.control.take_control()
    }
    fn restore_step(&self) {
        self.control.restore_step();
    }
    fn has_pending_control(&self) -> bool {
        self.control.has_requests()
    }
    fn acquire_prefix(
        &mut self,
        memory: &dyn GuestMemory,
        pc: u64,
        mode: ExecutionMode,
        bound: u32,
    ) -> Result<Acquired, ExecutionExit> {
        assert_eq!(
            bound, 1,
            "host instruction limit uses single-instruction entries"
        );
        self.engine.tail(memory, pc, mode, 1)
    }
    fn execute(
        &mut self,
        unit: Acquired,
        memory: &dyn GuestMemory,
        state: &mut GuestState,
        system: super::common::SystemInputs<'_>,
    ) -> super::common::ExecutionChunk {
        let result = match system {
            super::common::SystemInputs::Snapshot(snapshot) => {
                unit.execute(memory, state, snapshot, 1)
            }
            super::common::SystemInputs::Live(source) => {
                unit.execute_with_system_source(memory, state, source, 1)
            }
        };
        // This standalone one-instruction entry has returned and was never
        // published in a native cell; its executable owner can drop immediately.
        drop(unit);
        super::common::provider_chunk(result, 1)
    }
    fn invalidate(&mut self, address: u64, size: u64) {
        self.engine.invalidate(address, size);
    }
}

#[cfg(test)]
mod tests_artifact_restart;
#[cfg(test)]
mod tests_compile_error;
#[cfg(test)]
mod tests_lifetime;
#[cfg(test)]
mod tests_lookup;
#[cfg(test)]
#[expect(unsafe_code, reason = "the test harness invokes the raw native entry")]
mod tests_standalone;
#[cfg(test)]
mod tests_step;
#[cfg(test)]
mod tests_tier;
#[cfg(test)]
mod tests_tier_capture;

#[cfg(test)]
mod startup_tests {
    use super::*;
    use crate::x86_64::compiler::OptimizingProvider;
    use jinnxd_memory::{GuestAddressSpace, GuestBacking, PAGE_SIZE};
    fn memory() -> Arc<dyn GuestMemory + Send + Sync> {
        Arc::new(
            GuestAddressSpace::new(GuestBacking::new(PAGE_SIZE as usize).unwrap(), 32).unwrap(),
        )
    }
    #[test]
    fn worker_defaults_use_processor_count_and_lookahead_policy() {
        for (processors, ordinary, ahead) in [
            (1usize, vec![false], vec![false, true]),
            (8, vec![false], vec![false, true]),
            (12, vec![false, true], vec![false, true]),
            (
                18,
                vec![false, false, false, true],
                vec![false, false, false, true],
            ),
            (24, vec![false; 4], vec![false; 4]),
        ] {
            let mut options = CpuOptions {
                workers: (processors.saturating_sub(6) / 3).clamp(1, 4),
                ..Default::default()
            };
            assert_eq!(workers::worker_priorities(processors, &options), ordinary);
            options.translate_ahead = true;
            assert_eq!(workers::worker_priorities(processors, &options), ahead);
        }
        let disabled = CpuOptions {
            workers: 0,
            translate_ahead: true,
            ..Default::default()
        };
        assert!(workers::worker_priorities(8, &disabled).is_empty());
        assert!(!CpuOptions::default().translate_ahead);
    }
    #[test]
    fn translate_ahead_starts_two_workers_when_one_was_selected() {
        let mut count = 0;
        let engine = CpuEngine::start_with(
            memory(),
            Arc::new(OptimizingProvider::default()),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 1,
                translate_ahead: true,
                ..Default::default()
            },
            |shared, _| {
                count += 1;
                std::thread::Builder::new().spawn(move || worker(shared))
            },
        )
        .unwrap();
        assert_eq!(count, 2);
        drop(engine);
    }
    #[test]
    fn activation_failure_joins_workers_and_preserves_error() {
        let engine = CpuEngine::dormant(
            memory(),
            Arc::new(OptimizingProvider::default()),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 3,
                ..Default::default()
            },
        )
        .unwrap();
        let error = engine
            .activate_with(|shared, index| {
                if index == 2 {
                    return Err(std::io::Error::from_raw_os_error(13));
                }
                std::thread::Builder::new().spawn(move || worker(shared))
            })
            .unwrap_err();
        assert_eq!(error.raw_os_error(), Some(13));
        assert!(engine.is_shutdown());
        let repeated = engine
            .activate_with(|_, _| panic!("failed startup retried"))
            .unwrap_err();
        assert_eq!(repeated.kind(), error.kind());
        assert_eq!(repeated.to_string(), error.to_string());
    }
    #[test]
    fn concurrent_activation_finishes_and_shutdown_closes_admission() {
        let engine = Arc::new(
            CpuEngine::dormant(
                memory(),
                Arc::new(OptimizingProvider::default()),
                ProcessArchitecture::Aarch64,
                CpuOptions {
                    workers: 2,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let callers: Vec<_> = (0..2)
            .map(|_| {
                let engine = engine.clone();
                std::thread::spawn(move || engine.activate_workers().unwrap())
            })
            .collect();
        for caller in callers {
            caller.join().unwrap();
        }
        engine.shutdown();
        assert_eq!(
            engine.activate_workers().unwrap_err().kind(),
            std::io::ErrorKind::BrokenPipe
        );
    }
    #[test]
    fn shutdown_during_activation_joins_pool_and_rejects_admission() {
        let engine = Arc::new(
            CpuEngine::dormant(
                memory(),
                Arc::new(OptimizingProvider::default()),
                ProcessArchitecture::Aarch64,
                CpuOptions {
                    workers: 1,
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let (started, observed) = std::sync::mpsc::channel();
        let (release, proceed) = std::sync::mpsc::channel();
        let activating = engine.clone();
        let activation = std::thread::spawn(move || {
            activating.activate_with(|shared, _| {
                let handle = std::thread::spawn(move || worker(shared));
                started.send(()).unwrap();
                proceed
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .unwrap();
                Ok(handle)
            })
        });
        observed
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
        let closing = engine.clone();
        let shutdown = std::thread::spawn(move || closing.shutdown());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !engine.is_shutdown() {
            assert!(
                std::time::Instant::now() < deadline,
                "shutdown did not close admission"
            );
            std::thread::yield_now();
        }
        release.send(()).unwrap();
        assert_eq!(
            activation.join().unwrap().unwrap_err().kind(),
            std::io::ErrorKind::BrokenPipe
        );
        shutdown.join().unwrap();
        assert!(engine.activate_workers().is_err());
    }
    #[test]
    fn worker_start_failure_joins_workers_and_releases_owner() {
        let mut observed = None;
        let (tx, rx) = std::sync::mpsc::channel();
        let result = CpuEngine::start_with(
            memory(),
            Arc::new(OptimizingProvider::default()),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 3,
                ..Default::default()
            },
            |shared, index| {
                observed = Some(Arc::downgrade(&shared));
                if index == 2 {
                    return Err(std::io::Error::other("injected worker startup failure"));
                }
                let tx = tx.clone();
                let handle = std::thread::Builder::new().spawn(move || {
                    tx.send(()).unwrap();
                    worker(shared);
                })?;
                rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
                Ok(handle)
            },
        );
        assert!(result.err().unwrap().to_string().contains("injected"));
        assert!(observed.unwrap().upgrade().is_none());
    }
    #[test]
    fn invalid_capacities_fail_before_any_worker_is_started() {
        for options in [
            CpuOptions {
                cache_capacity: Some(0),
                ..Default::default()
            },
            CpuOptions {
                lookahead_capacity: 0,
                ..Default::default()
            },
        ] {
            let result = CpuEngine::start_with(
                memory(),
                Arc::new(OptimizingProvider::default()),
                ProcessArchitecture::Aarch64,
                options,
                |_, _| panic!("invalid configuration started a worker"),
            );
            assert_eq!(
                result.err().unwrap().kind(),
                std::io::ErrorKind::InvalidInput
            );
        }
    }
}

#[cfg(test)]
mod tests_borrowed_memory;
