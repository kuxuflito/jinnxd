//! Process ownership, retained resources and persistent native guest execution.

use crate::{
    KernelError, PageState, PreparedProcessMemory, Resource, ResourceLimit,
    handles::HandleTable,
    thread::{Thread, ThreadId, ThreadIdentity},
};
use jinnxd_cpu::{
    dispatch::lifecycle::{CpuEngine, CpuOptions, ExecutionExit},
    dispatch::persistence_session::{PersistenceSession, PersistentPaths},
    guest::ExecutionMode,
};
use jinnxd_memory::{GuestMemory, GuestMemoryError, PAGE_SIZE};
use std::{
    collections::{BTreeMap, TryReserveError},
    fmt,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering},
    },
};
mod cpu_fault;
pub(crate) mod current;
pub use cpu_fault::CpuFaultSnapshot;
mod debugger;
mod environment;
mod execution;
pub use debugger::{DebugStop, DebugThreadInfo};
pub use environment::{GpuReady, ProcessExecutionEnvironment, ProcessNotification};
mod guest_call;
mod halt;
mod host;
mod host_mutex;
mod host_wait;
pub use host::{
    HostedCallbackGuard, HostedRetirementCaller, HostedThread, HostedThreadError,
    current_retirement_caller,
};
pub use host_mutex::with_user_mutex_in_host_function;
pub use host_wait::{HostWait, wait_in_host_function};
mod owner;
mod ownership;
pub use owner::ProcessExecutionOwner;
pub(crate) use ownership::TlsFrame;
pub(crate) use termination::TerminationRequest;
mod pending;
mod retirement;
mod termination;
mod threads;
pub(crate) use execution::HostFacade;
pub use execution::ThreadSlot;
pub use ownership::{
    ProcessIdentity, ProcessResources, ThreadRetirementError, ThreadRetirementFault,
};

#[derive(Clone, Copy, Debug)]
pub struct ProcessConfig {
    pub process_id: u64,
    pub main_thread_id: u64,
    /// Image and stack reservation limit; TLS uses the separate page limit.
    pub memory_limit: u64,
    pub thread_limit: u32,
    pub tls_page_limit: u32,
    pub check_kernel_version: bool,
    pub allow_code_memory_for_jit: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessStatus {
    Created,
    Started,
    Exiting,
    Exited,
}

#[derive(Debug)]
pub enum ProcessError {
    Kernel(KernelError),
    InvalidConfig,
    UnsupportedLaunchProfile,
    ExistingMainStack,
    CallerCoreIndex(i32),
    UninitializedHandleTable,
    Allocation(TryReserveError),
    Memory(GuestMemoryError),
    Host(std::io::Error),
    WouldSelfJoin,
    NoCurrentThread,
    HostedCallbackFailed {
        process_id: u64,
    },
    HostedCallbackReturnedWithoutExit {
        process_id: u64,
        thread_id: ThreadId,
    },
    Preparation(crate::PreparationError),
    Scheduler(crate::SchedulerError),
    Retirement(Box<crate::KernelRetirementFault>),
    Termination(Arc<ProcessHalt>),
}
impl fmt::Display for ProcessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Kernel(error) => write!(f, "kernel startup returned {:#x}", error.result_code()),
            Self::InvalidConfig => {
                f.write_str("invalid process identifier or launch configuration")
            }
            Self::UnsupportedLaunchProfile => {
                f.write_str("main core is unavailable in the configured platform")
            }
            Self::ExistingMainStack => f.write_str("startup encountered an existing main stack"),
            Self::CallerCoreIndex(core) => {
                write!(f, "pinned-thread index is out of bounds: {core}")
            }
            Self::UninitializedHandleTable => {
                f.write_str("startup cleanup encountered an uninitialized handle table")
            }
            Self::Allocation(error) => write!(f, "process metadata allocation failed: {error}"),
            Self::Memory(error) => error.fmt(f),
            Self::Host(error) => error.fmt(f),
            Self::NoCurrentThread => f.write_str("resource condition wait has no current thread"),
            Self::WouldSelfJoin => {
                f.write_str("a guest thread cannot join its own native execution")
            }
            Self::HostedCallbackFailed { process_id } => {
                write!(f, "hosted callback for process {process_id} failed")
            }
            Self::HostedCallbackReturnedWithoutExit {
                process_id,
                thread_id,
            } => write!(
                f,
                "hosted callback for process {process_id} returned without exiting {thread_id:?}"
            ),
            Self::Preparation(error) => error.fmt(f),
            Self::Scheduler(error) => write!(f, "scheduler operation failed: {error:?}"),
            Self::Retirement(error) => write!(f, "object retirement failed: {error:?}"),
            Self::Termination(error) => write!(f, "process termination failed: {error:?}"),
        }
    }
}
impl std::error::Error for ProcessError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Allocation(error) => Some(error),
            Self::Memory(error) => Some(error),
            Self::Host(error) => Some(error),
            Self::Preparation(error) => Some(error),
            _ => None,
        }
    }
}
impl From<KernelError> for ProcessError {
    fn from(error: KernelError) -> Self {
        Self::Kernel(error)
    }
}
impl From<GuestMemoryError> for ProcessError {
    fn from(error: GuestMemoryError) -> Self {
        Self::Memory(error)
    }
}
impl From<TryReserveError> for ProcessError {
    fn from(error: TryReserveError) -> Self {
        Self::Allocation(error)
    }
}
impl From<crate::SchedulerError> for ProcessError {
    fn from(error: crate::SchedulerError) -> Self {
        match error {
            crate::SchedulerError::Kernel(error) => Self::Kernel(error),
            error => Self::Scheduler(error),
        }
    }
}
impl From<crate::KernelRetirementFault> for ProcessError {
    fn from(error: crate::KernelRetirementFault) -> Self {
        Self::Retirement(Box::new(error))
    }
}

/// Terminal host diagnostics. These are not delivered to the guest as exceptions or results.
#[derive(Debug)]
pub enum ProcessHalt {
    NativeThreadPanicked,
    Cpu(ExecutionExit),
    Svc(crate::svc::SvcFault),
    Scheduler(crate::SchedulerError),
    Retirement(crate::KernelRetirementFault),
    UnsupportedSvc { address: u64, immediate: u32 },
}

#[derive(Clone, Copy)]
struct StartupAccounting {
    tls_slots: u8,
    reserved_memory: u64,
    reserved_threads: u32,
    heap_capacity: u64,
    main_thread_stack_size: u64,
    main_thread_stack_top: u64,
    ever_started: bool,
}
struct CpuOwner {
    workers_started: bool,
    memory: Option<Arc<PreparedProcessMemory>>,
    engine: Option<Arc<CpuEngine>>,
    persistence: Option<PersistenceSession>,
    error: Option<String>,
}
pub(crate) struct RunningThreads {
    pub slots: BTreeMap<ThreadId, Arc<ThreadSlot>>,
    pub references: BTreeMap<ThreadId, crate::KernelReference>,
}
/// Shared process ownership with independently owned thread continuations.
/// Native execution and SVC dispatch hold no process driver or registry guard.
pub struct Process {
    // Kernel admission takes identity.lifecycle before scheduler. Scheduler
    // precedes entry, debugger and thread lookup locks when nesting is required;
    // the kernel termination request precedes the owner queue.
    // Record/map transactions release before guest memory or kernel callbacks.
    // Kernel termination admission may set identity.status to Exiting while
    // an already leased context still completes against Started execution.
    execution_status: AtomicU8,
    cpu_owner: Mutex<CpuOwner>,
    /// Shared with each CPU engine the process creates, which compiles calls to them.
    host_functions: Arc<jinnxd_cpu::guest::HostFunctions>,
    accounting: Mutex<StartupAccounting>,
    pub(crate) kernel: Arc<crate::KernelRegistry>,
    pub(crate) config: ProcessConfig,
    assigned_main_thread: AtomicU64,
    start_claimed: AtomicBool,
    execution_stop: AtomicBool,
    hosted_callback_returned: AtomicBool,
    hosted_callback_failed: AtomicBool,
    exit_notified: AtomicBool,
    halt_notified: AtomicBool,
    termination_started: AtomicBool,
    termination_complete: crate::wake::NativeCompletion,
    admission_open: AtomicBool,
    environment: Mutex<Arc<ProcessExecutionEnvironment>>,
    native_threads: Mutex<BTreeMap<ThreadId, Arc<ThreadSlot>>>,
    native_join: Mutex<()>,
    native_start: Mutex<()>,
    native_teardown: Mutex<owner::NativeTeardown>,
    native_teardown_changed: std::sync::Condvar,
    pub(crate) resources: Arc<ProcessResources>,
    pub(crate) identity: Arc<ProcessIdentity>,
    pub(crate) process_reference: Mutex<Option<crate::KernelReference>>,
    pub(crate) handles: Arc<crate::HandleTableLock>,
    pub(crate) threads: Mutex<BTreeMap<ThreadId, std::sync::Weak<ThreadSlot>>>,
    pub(crate) running: Mutex<RunningThreads>,
    pub(crate) scheduler: Arc<crate::SchedulerLock>,
    pub(crate) next_thread_id: Arc<AtomicU64>,
    halt: halt::HaltState,
    debugger: Mutex<Option<debugger::DebugState>>,
    pub(crate) asynchronous_ipc: Mutex<Vec<crate::ipc::RequestTicket>>,
    pub(crate) fault_backings: Mutex<Vec<crate::RetainedObject>>,
    teardown_stopped: Mutex<bool>,
}

/// A failed bulk destructor stops before releasing the remaining owners.
/// The kernel retains them without retaining the mutable process or itself.
pub(crate) struct RetainedProcessTeardown {
    _resources: Arc<ProcessResources>,
    pub(crate) identity: Arc<ProcessIdentity>,
    _handles: Arc<crate::HandleTableLock>,
    _threads: BTreeMap<ThreadId, Arc<ThreadSlot>>,
    _running_references: BTreeMap<ThreadId, crate::KernelReference>,
    _asynchronous_ipc: Vec<crate::ipc::RequestTicket>,
    _fault_backings: Vec<crate::RetainedObject>,
}
impl RetainedProcessTeardown {
    pub(crate) fn resources_memory_owner(&self) -> Arc<crate::MemoryRetirementOwner> {
        self._resources.memory.retirement_owner()
    }
    pub(crate) fn fallback_memory_owner(&self) -> Arc<crate::MemoryRetirementOwner> {
        self._resources.memory.2.clone()
    }
}
impl Drop for RetainedProcessTeardown {
    fn drop(&mut self) {
        // Native kernel disposal is not a retry of the failed kernel destructor.
        // Drain owners while backing is retained, then disarm logical release.
        let handles = self._handles.lock().unwrap().drain();
        for owner in handles {
            owner.abandon();
        }
        for (_, owner) in std::mem::take(&mut self._running_references) {
            owner.abandon();
        }
    }
}
impl Process {
    #[cfg(test)]
    fn accounting_snapshot(&self) -> StartupAccounting {
        *self.accounting.lock().unwrap()
    }
    pub fn scheduler_wake(&self) -> crate::SchedulerWake {
        self.scheduler.wake_handle()
    }

    pub(crate) fn reserve_image(
        input: &crate::ProcessMemoryInput,
        limit: &Arc<ResourceLimit>,
    ) -> Result<Option<crate::ResourceReservation>, ProcessError> {
        let personal = if input.memory_region() == crate::MemoryRegion::Applet {
            0
        } else {
            input.metadata().system_resource_size
        };
        let size = input
            .code_size()
            .checked_add(personal)
            .ok_or(KernelError::OutOfMemory)?;
        if size == 0 {
            return Ok(None);
        }
        Ok(Some(limit.reserve(
            Resource::Memory,
            i64::try_from(size).map_err(|_| KernelError::ResourceLimitExceeded)?,
        )?))
    }

    pub(crate) fn new_from_input(
        input: crate::ProcessMemoryInput,
        config: ProcessConfig,
        limit: Arc<ResourceLimit>,
        kernel: Arc<crate::KernelRegistry>,
        next_thread_id: Arc<AtomicU64>,
        mut charge: Option<crate::ResourceReservation>,
    ) -> Result<ProcessExecutionOwner, ProcessError> {
        if config.process_id < 0x51 || config.process_id == u64::MAX {
            if let Some(charge) = charge.take() {
                charge.abandon();
            }
            return Err(ProcessError::InvalidConfig);
        }
        let image_size = input.code_size();
        let personal_mm = if input.memory_region() == crate::MemoryRegion::Applet {
            0
        } else {
            input.metadata().system_resource_size
        };
        let initial_usage = image_size
            .checked_add(personal_mm)
            .ok_or(KernelError::OutOfMemory)?;
        let block_slab = if input.metadata().system_resource_size != 0 {
            crate::MemoryBlockSlab::new(input.metadata().system_resource_size)
        } else if input.metadata().creation_flags & 0x40 != 0 {
            kernel.large_memory_blocks.clone()
        } else {
            kernel.small_memory_blocks.clone()
        };
        let host_functions = Arc::new(jinnxd_cpu::guest::HostFunctions::new(
            crate::layout::HOST_FUNCTIONS,
        ));
        let initialized = (|| -> Result<_, ProcessError> {
            let has_guest_code = input.has_guest_code();
            let architecture = input.metadata().architecture();
            let address_space = input.create_address_space(Some(kernel.memory_pools.clone()))?;
            let cpu = if has_guest_code {
                let engine = CpuEngine::native_dormant(
                    address_space.cpu_memory(),
                    architecture,
                    CpuOptions::default(),
                )
                .map_err(ProcessError::Host)?;
                engine.bind_host_functions(host_functions.clone());
                Some(Arc::new(engine))
            } else {
                None
            };
            let mut initialization = address_space
                .initialize_memory_with_context_ids(Some(block_slab), &kernel.context_ids)?;
            initialization
                .memory()
                .bind_retirement_owner(&kernel.memory_retirement_owner);
            initialization.initialize_capabilities(kernel.scheduler.platform())?;
            let memory = initialization.memory_mut();
            memory.prepare_reservations(usize::from(charge.is_some()))?;
            let version = memory.capabilities().intended_kernel_version();
            if config.check_kernel_version && !version.is_supported() {
                return Err(KernelError::InvalidCombination.into());
            }
            if config.tls_page_limit == 0 {
                return Err(KernelError::OutOfMemory.into());
            }
            let exception_tls = memory.retained_owner().allocate_pages(
                memory.layout().tls_io.clone(),
                PAGE_SIZE,
                PageState::ThreadLocal,
                crate::Permission::ReadWrite,
            )?;
            memory.write(exception_tls, &[0; 0x200])?;
            let exception_frame = TlsFrame::resolve(&memory.retained_owner(), exception_tls)?;
            memory.bind_resource_limit(limit.clone())?;
            if let Some(charge) = charge.take() {
                memory.retain_reservation(charge)?;
            }
            let memory = initialization.load_modules()?;
            if !kernel
                .scheduler
                .platform()
                .contains(i32::from(memory.metadata().default_cpu_id))
            {
                return Err(ProcessError::UnsupportedLaunchProfile);
            }
            Ok((memory, exception_tls, exception_frame, cpu))
        })();
        let (memory, exception_tls, exception_frame, cpu) = match initialized {
            Ok(initialized) => initialized,
            Err(error) => {
                if let Some(charge) = charge.take() {
                    if matches!(error, ProcessError::Kernel(_)) {
                        charge.release();
                    } else {
                        charge.abandon();
                    }
                }
                return Err(error);
            }
        };
        let scheduler = kernel.scheduler.clone();
        let resources = Arc::new(ProcessResources {
            memory: memory.retained_owner(),
            resource_limit: limit,
            termination_requested: Arc::new(AtomicBool::new(false)),
            thread_count: std::sync::atomic::AtomicI32::new(0),
            status: Arc::new(AtomicU8::new(ProcessStatus::Created as u8)),
            tls: Mutex::new(ownership::ThreadLocals {
                pages: BTreeMap::from([(exception_tls, 1)]),
                frames: BTreeMap::from([(exception_tls, exception_frame)]),
                threads: BTreeMap::new(),
                page_limit: config.tls_page_limit,
            }),
        });
        let capacity = memory.layout().heap.end - memory.layout().heap.start
            + if memory.layout().mode == crate::AddressSpaceMode::Bit32WithoutAlias {
                memory.layout().alias.end - memory.layout().alias.start
            } else {
                0
            };
        let identity = Arc::new(ProcessIdentity {
            execution: std::sync::OnceLock::new(),
            lifecycle: Mutex::new(()),
            references: crate::KernelReferences::new(),
            retirement_owner: Arc::downgrade(&kernel.retirement_owner),
            context_disposed: AtomicBool::new(false),
            retained_halt: Mutex::new(None),
            id: config.process_id,
            resources: resources.clone(),
            metadata: Arc::new(memory.metadata().clone()),
            layout: memory.layout().clone(),
            capabilities: memory.capabilities().clone(),
            image_size,
            personal_mm_heap_size: personal_mm,
            memory_capacity: capacity,
            allow_code_memory_for_jit: config.allow_code_memory_for_jit,
            exception_tls,
            random_entropy: [0; 4],
            synchronization: crate::synchronization::SourceState::new(scheduler.wake()),
            signaled: AtomicBool::new(false),
            status: resources.status.clone(),
            paused: AtomicBool::new(false),
            memory_usage: AtomicU64::new(initial_usage),
            heap_capacity: AtomicU64::new(0),
            cpu_time_ns: AtomicU64::new(0),
            termination_requested: resources.termination_requested.clone(),
            event: kernel
                .scheduler
                .lock()
                .unwrap()
                .wake_handle()
                .process_event(config.process_id),
        });
        let counted_owner: Arc<dyn crate::CountedObject> = identity.clone();
        memory
            .retained_owner()
            .bind_process_owner(Arc::downgrade(&counted_owner));
        if let Some(cpu) = &cpu {
            memory.retained_owner().bind_translations(cpu.invalidator());
        }
        kernel.register_process(config.process_id, &identity);
        Ok(ProcessExecutionOwner::new(Self {
            assigned_main_thread: AtomicU64::new(config.main_thread_id),
            start_claimed: AtomicBool::new(false),
            execution_stop: AtomicBool::new(false),
            hosted_callback_returned: AtomicBool::new(false),
            hosted_callback_failed: AtomicBool::new(false),
            exit_notified: AtomicBool::new(false),
            halt_notified: AtomicBool::new(false),
            termination_started: AtomicBool::new(false),
            termination_complete: crate::wake::NativeCompletion::default(),
            admission_open: AtomicBool::new(true),
            environment: Mutex::new(Arc::new(ProcessExecutionEnvironment {
                system: Arc::new(execution::KernelClock {
                    wake: scheduler.wake().clone(),
                    platform: scheduler.platform(),
                }),
                stop: Arc::new(AtomicBool::new(false)),
                notify: None,
                gpu_ready: None,
            })),
            native_threads: Mutex::new(BTreeMap::new()),
            native_join: Mutex::new(()),
            native_start: Mutex::new(()),
            native_teardown: Mutex::new(owner::NativeTeardown::new()),
            native_teardown_changed: std::sync::Condvar::new(),
            execution_status: AtomicU8::new(ProcessStatus::Created as u8),
            cpu_owner: Mutex::new(CpuOwner {
                workers_started: false,
                memory: Some(Arc::new(memory)),
                engine: cpu,
                persistence: None,
                error: None,
            }),
            host_functions,
            accounting: Mutex::new(StartupAccounting {
                tls_slots: 1,
                reserved_memory: initial_usage,
                reserved_threads: 0,
                heap_capacity: 0,
                main_thread_stack_size: 0,
                main_thread_stack_top: 0,
                ever_started: false,
            }),
            kernel,
            config,
            resources,
            process_reference: Mutex::new(Some(crate::KernelReference::initial(identity.clone()))),
            identity,
            handles: Arc::new(crate::HandleTableLock::new(HandleTable::new(1)?)),
            threads: Mutex::new(BTreeMap::new()),
            running: Mutex::new(RunningThreads {
                slots: BTreeMap::new(),
                references: BTreeMap::new(),
            }),
            scheduler,
            next_thread_id,
            halt: halt::HaltState::default(),
            debugger: Mutex::new(None),
            asynchronous_ipc: Mutex::new(Vec::new()),
            fault_backings: Mutex::new(Vec::new()),
            teardown_stopped: Mutex::new(false),
        }))
    }

    pub fn start(&self) -> Result<(), ProcessError> {
        self.start_main_thread(false)
    }
    /// Returns the main thread identity assigned by process startup.
    pub fn main_thread_id(&self) -> ThreadId {
        ThreadId(self.assigned_main_thread.load(Ordering::Acquire))
    }
    pub fn start_hosted(&self) -> Result<(), ProcessError> {
        self.start_main_thread(true)
    }
    fn start_main_thread(&self, hosted: bool) -> Result<(), ProcessError> {
        {
            let _admission = self.identity.lifecycle.lock().unwrap();
            if self.status() != ProcessStatus::Created
                || self.start_claimed.swap(true, Ordering::AcqRel)
            {
                return Err(KernelError::InvalidState.into());
            }
        }
        struct StartClaim<'a>(&'a AtomicBool);
        impl Drop for StartClaim<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _start_claim = StartClaim(&self.start_claimed);
        // The handle table is uninitialized before Start. Native callers may not
        // populate it with objects before Start installs its fresh table.
        if self.accounting.lock().unwrap().main_thread_stack_size == 0
            && !self.handles.lock().unwrap().is_empty()
        {
            return Err(ProcessError::InvalidConfig);
        }
        let mut thread_charge = Some(self.resources.resource_limit.reserve(Resource::Thread, 1)?);
        if self.accounting.lock().unwrap().main_thread_stack_size != 0 {
            thread_charge.take().unwrap().abandon();
            return Err(ProcessError::ExistingMainStack);
        }
        let metadata = self.identity.metadata.clone();
        let stack_size =
            metadata.main_thread_stack_size.wrapping_add(PAGE_SIZE - 1) & !(PAGE_SIZE - 1);
        let image_size = self.identity.image_size;
        let capacity = self.identity.memory_capacity;
        let needed = image_size
            .checked_add(stack_size)
            .ok_or(KernelError::OutOfMemory)?;
        if needed > capacity {
            return Err(KernelError::OutOfMemory.into());
        }
        let mut stack_charge = if stack_size == 0 {
            None
        } else {
            Some(self.resources.resource_limit.reserve(
                Resource::Memory,
                i64::try_from(stack_size).map_err(|_| KernelError::ResourceLimitExceeded)?,
            )?)
        };
        let mut initial_thread = None;
        let mut main_thread = None;
        let mut attempted_start = false;
        let mut table_initialized = false;
        let startup = (|| -> Result<(), ProcessError> {
            self.resources
                .memory
                .prepare_reservations(usize::from(stack_charge.is_some()))?;
            if stack_size != 0 {
                let bottom = self.resources.memory.allocate_pages(
                    self.identity.layout.stack.clone(),
                    stack_size,
                    PageState::Stack,
                    crate::Permission::ReadWrite,
                )?;
                let mut accounting = self.accounting.lock().unwrap();
                accounting.main_thread_stack_size = stack_size;
                accounting.main_thread_stack_top = bottom + stack_size;
            }
            let heap_capacity = capacity - needed;
            self.accounting.lock().unwrap().heap_capacity = heap_capacity;
            self.resources.memory.set_heap_capacity(heap_capacity);
            self.identity
                .heap_capacity
                .store(heap_capacity, Ordering::Release);
            *self.handles.lock().unwrap() =
                HandleTable::new(self.identity.capabilities.handle_table_size)?;
            table_initialized = true;

            // Thread initialization allocates and clears TLS before assigning its UID.
            let tls = self.resources.allocate_tls()?;
            self.resources.memory.write(tls.0, &[0; 0x200])?;
            self.assigned_main_thread.store(
                self.next_thread_id.fetch_add(1, Ordering::AcqRel),
                Ordering::Release,
            );
            let id = self.main_thread_id();
            let identity = ThreadIdentity::new(
                id,
                self.config.process_id,
                self.resources.clone(),
                thread_charge.take().unwrap(),
                self.scheduler.wake(),
            );
            self.resources.attach_thread_tls(id, tls.0);
            let mode = metadata.entry_mode();
            let slot = ThreadSlot::new(
                Thread::new(
                    identity.clone(),
                    mode,
                    self.cpu_owner
                        .lock()
                        .unwrap()
                        .memory
                        .clone()
                        .unwrap()
                        .entrypoint(),
                    0,
                    self.accounting.lock().unwrap().main_thread_stack_top,
                    tls,
                    0,
                ),
                &self.kernel,
                &self.identity,
            );
            slot.hosted.store(hosted, Ordering::Release);
            initial_thread = Some(crate::KernelReference::initial(slot.clone()));
            main_thread = Some(slot.clone());
            self.scheduler.lock().unwrap().register_context(
                id,
                self.config.process_id,
                metadata.main_thread_priority,
                usize::from(metadata.default_cpu_id),
                identity.control.clone(),
                identity.scheduling.clone(),
            )?;
            if hosted {
                self.scheduler.lock().unwrap().make_hosted(id)?;
            }
            if self.identity.paused.load(Ordering::Acquire) {
                self.scheduler
                    .lock()
                    .unwrap()
                    .suspend(id, crate::PauseReason::Process)?;
            }
            self.scheduler
                .lock()
                .unwrap()
                .attach_termination_flag(id, identity.termination_requested.clone())?;
            self.threads
                .lock()
                .unwrap()
                .insert(id, Arc::downgrade(&slot));
            if self
                .debugger
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|debug| debug.stopped)
            {
                self.scheduler
                    .lock()
                    .unwrap()
                    .suspend(id, crate::PauseReason::Thread)?;
            }
            let handle = self.insert_thread_handle(&slot)?;
            // SAFETY: Main admission is closed and this slot has no executing native owner.
            #[expect(
                unsafe_code,
                reason = "main-thread admission is closed during architectural initialization"
            )]
            unsafe {
                slot.thread
                    .context
                    .with(|context| context.state.registers.x[1] = u64::from(handle))
            };
            let reserved_memory = needed + self.identity.personal_mm_heap_size;
            {
                let mut accounting = self.accounting.lock().unwrap();
                accounting.tls_slots = 2;
                accounting.reserved_memory = reserved_memory;
                accounting.reserved_threads = 1;
            }
            self.identity
                .memory_usage
                .store(reserved_memory, Ordering::Release);
            self.set_status(ProcessStatus::Started);
            attempted_start = true;
            self.publish_thread_start(slot, hosted)?;
            Ok(())
        })();
        if matches!(startup, Err(ProcessError::Kernel(_))) && attempted_start {
            self.set_status(ProcessStatus::Created);
        }
        match startup {
            Ok(()) => {
                Self::release_startup_reference(initial_thread.take().unwrap().into_owned())?;
                if let Some(charge) = stack_charge.take() {
                    self.resources.memory.retain_reservation(charge)?;
                }
                self.accounting.lock().unwrap().ever_started = true;
                Ok(())
            }
            Err(ProcessError::Kernel(error)) => {
                // Cleanup after a returned error stops at the first host fault.
                let cleanup = (|| -> Result<(), ProcessError> {
                    if !table_initialized {
                        return Err(ProcessError::UninitializedHandleTable);
                    }
                    self.handles.destroy(&crate::RetirementContext::native())?;
                    if let Some(reference) = initial_thread.take() {
                        Self::release_startup_reference(reference.into_owned())?;
                    }
                    let (stack_size, stack_top) = {
                        let accounting = self.accounting.lock().unwrap();
                        (
                            accounting.main_thread_stack_size,
                            accounting.main_thread_stack_top,
                        )
                    };
                    if stack_size != 0 {
                        let bottom = stack_top - stack_size;
                        match self
                            .resources
                            .memory
                            .release_startup(bottom..stack_top, PageState::Stack)
                        {
                            Ok(()) | Err(crate::PreparationError::Kernel(_)) => {}
                            Err(fault) => return Err(fault.into()),
                        }
                        self.accounting.lock().unwrap().main_thread_stack_size = 0;
                    }
                    if let Some(charge) = stack_charge.take() {
                        charge.release();
                    }
                    if let Some(charge) = thread_charge.take() {
                        charge.release();
                    } else {
                        // Destroy already released an initialized thread's current
                        // count. Start's explicit release still debits both ledgers.
                        self.resources
                            .resource_limit
                            .release_unreserved(Resource::Thread, 1);
                    }
                    if attempted_start {
                        Self::release_startup_reference(crate::OwnedObject::raw_release(
                            main_thread.as_ref().unwrap().clone(),
                        ))?;
                    }
                    let reserved_memory = image_size + self.identity.personal_mm_heap_size;
                    {
                        let mut accounting = self.accounting.lock().unwrap();
                        accounting.tls_slots = 1;
                        accounting.reserved_memory = reserved_memory;
                        accounting.reserved_threads = 0;
                    }
                    self.identity
                        .memory_usage
                        .store(reserved_memory, Ordering::Release);
                    Ok(())
                })();
                if let Some(charge) = stack_charge.take() {
                    charge.abandon();
                }
                if let Some(charge) = thread_charge.take() {
                    charge.abandon();
                }
                if let Some(reference) = initial_thread.take() {
                    reference.abandon();
                }
                if let Err(fault) = cleanup {
                    *self.teardown_stopped.lock().unwrap() = true;
                    if let Some(slot) = main_thread {
                        self.retain_fault_backing(slot);
                    }
                    return Err(fault);
                }
                Err(error.into())
            }
            Err(fault) => {
                *self.teardown_stopped.lock().unwrap() = true;
                if let Some(slot) = main_thread {
                    self.retain_fault_backing(slot);
                }
                // A fault in initialization or Start releases none of these charges.
                if let Some(charge) = stack_charge.take() {
                    charge.abandon();
                }
                if let Some(charge) = thread_charge.take() {
                    charge.abandon();
                }
                if let Some(reference) = initial_thread.take() {
                    reference.abandon();
                }
                Err(fault)
            }
        }
    }
    fn release_startup_reference(
        action: crate::references::OwnedObject,
    ) -> Result<(), ProcessError> {
        action
            .release(&crate::RetirementContext::native())
            .map_err(Into::into)
    }
    fn set_status(&self, status: ProcessStatus) {
        self.execution_status.store(status as u8, Ordering::Release);
        self.identity.set_status(status);
    }
    pub fn status(&self) -> ProcessStatus {
        match self.execution_status.load(Ordering::Acquire) {
            0 => ProcessStatus::Created,
            1 => ProcessStatus::Started,
            2 => ProcessStatus::Exiting,
            _ => ProcessStatus::Exited,
        }
    }
    pub fn identity(&self) -> Arc<ProcessIdentity> {
        self.identity.clone()
    }
    pub(crate) fn system_tick(&self) -> u64 {
        self.ticks(self.now_ns())
    }
    /// Guest counter ticks in `ns` nanoseconds.
    pub(crate) fn ticks(&self, ns: u64) -> u64 {
        self.scheduler.platform().nanoseconds_to_ticks(ns)
    }
    pub fn memory(&self) -> Option<Arc<PreparedProcessMemory>> {
        self.cpu_owner.lock().unwrap().memory.clone()
    }
    /// The host functions guest code of this process can call.
    pub fn host_functions(&self) -> &jinnxd_cpu::guest::HostFunctions {
        &self.host_functions
    }
    /// Retains the native cache owner. Process termination still closes admission
    /// and joins its workers before releasing the process's memory ownership.
    pub fn cpu_engine(&self) -> Option<Arc<CpuEngine>> {
        self.cpu_owner.lock().unwrap().engine.clone()
    }
    /// Launch configuration is installed before any thread or persistence writer
    /// can observe this engine. A running process cannot replace its CPU owner.
    pub fn configure_cpu(&self, options: CpuOptions) -> Result<(), ProcessError> {
        let mut owner = self.cpu_owner.lock().unwrap();
        if self.status() != ProcessStatus::Created
            || owner.persistence.is_some()
            || self.execution_stop.load(Ordering::Acquire)
            || self.identity.context_disposed.load(Ordering::Acquire)
        {
            return Err(KernelError::InvalidState.into());
        }
        let memory = owner.memory.clone().ok_or(KernelError::InvalidState)?;
        let next = Arc::new(
            CpuEngine::native_dormant(
                crate::loading::retained_cpu_memory(&memory.retained_owner()),
                self.identity.metadata.architecture(),
                options,
            )
            .map_err(ProcessError::Host)?,
        );
        // The process code region is prepared once; each image's page-aligned
        // text is then registered.
        let code = memory.code_range();
        next.prepare_code_range(code.start, code.end - code.start)
            .map_err(|error| ProcessError::Host(std::io::Error::other(error.to_string())))?;
        for module in memory.modules() {
            let size = module.text.end - module.text.start;
            next.register_text_range(
                module.text.start,
                size.wrapping_add(jinnxd_memory::PAGE_MASK) & !jinnxd_memory::PAGE_MASK,
            );
        }
        memory
            .retained_owner()
            .bind_translations(next.invalidator());
        next.bind_host_functions(self.host_functions.clone());
        owner.workers_started = false;
        let previous = owner.engine.replace(next);
        drop(owner);
        if let Some(previous) = previous {
            previous.shutdown();
        }
        Ok(())
    }
    /// Application policy supplies the paths after CPU configuration. The process
    /// owns close so natural guest exit cannot discard the final native cache tail.
    pub fn start_cpu_persistence(&self, paths: PersistentPaths) -> Result<(), ProcessError> {
        let mut owner = self.cpu_owner.lock().unwrap();
        if self.status() != ProcessStatus::Created
            || owner.persistence.is_some()
            || self.execution_stop.load(Ordering::Acquire)
            || self.identity.context_disposed.load(Ordering::Acquire)
        {
            return Err(KernelError::InvalidState.into());
        }
        let engine = owner.engine.clone().ok_or(KernelError::InvalidState)?;
        owner.persistence =
            Some(PersistenceSession::start(engine, paths).map_err(ProcessError::Host)?);
        Ok(())
    }

    pub fn cpu_persistence_error(&self) -> Option<String> {
        let owner = self.cpu_owner.lock().unwrap();
        owner.error.clone().or_else(|| {
            owner
                .persistence
                .as_ref()
                .and_then(PersistenceSession::last_error)
        })
    }
    pub(super) fn close_cpu_persistence(&self) {
        let persistence = self.cpu_owner.lock().unwrap().persistence.take();
        if let Some(mut persistence) = persistence
            && let Err(error) = persistence.close()
        {
            self.cpu_owner.lock().unwrap().error = Some(error.to_string());
        }
    }
    /// Reads the scheduler clock without the scheduler lock, so callers may
    /// hold locks ordered below it (a thread slot entry, the handle table).
    pub(crate) fn now_ns(&self) -> u64 {
        self.scheduler.wake().elapsed_ns()
    }
    pub(crate) fn retain_fault_backing(&self, object: crate::RetainedObject) {
        *self.teardown_stopped.lock().unwrap() = true;
        self.fault_backings.lock().unwrap().push(object);
    }
}

impl From<crate::PreparationError> for ProcessError {
    fn from(error: crate::PreparationError) -> Self {
        match error {
            crate::PreparationError::Kernel(error) => Self::Kernel(error),
            crate::PreparationError::ResourceWait(error) => *error,
            crate::PreparationError::Memory(error) => Self::Memory(error),
            other => Self::Preparation(other),
        }
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        // Lifecycle owners have cancelled execution. Backing disposal never
        // replays an unfinished logical destructor or its skipped decrements.
        if let Some(mut persistence) = self.cpu_owner.get_mut().unwrap().persistence.take()
            && let Err(error) = persistence.close()
        {
            log::warn!("CPU cache shutdown: {error}");
        }
        if let Some(engine) = self.cpu_owner.get_mut().unwrap().engine.take() {
            engine.shutdown();
        }
        if let Some(reference) = self.process_reference.get_mut().unwrap().take() {
            reference.abandon();
        }
        *self.identity.retained_halt.lock().unwrap() = self.halt.get_mut().unwrap().clone();
        if self.status() != ProcessStatus::Exited || self.halt.get_mut().unwrap().is_some() {
            let running = self.running.get_mut().unwrap();
            self.kernel
                .stopped_teardowns
                .lock()
                .unwrap()
                .push(RetainedProcessTeardown {
                    _resources: self.resources.clone(),
                    identity: self.identity.clone(),
                    _handles: self.handles.clone(),
                    _threads: std::mem::take(&mut running.slots),
                    _running_references: std::mem::take(&mut running.references),
                    _asynchronous_ipc: std::mem::take(self.asynchronous_ipc.get_mut().unwrap()),
                    _fault_backings: std::mem::take(self.fault_backings.get_mut().unwrap()),
                });
        }
    }
}

#[cfg(test)]
mod concurrency_tests;
#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod native_tests;
