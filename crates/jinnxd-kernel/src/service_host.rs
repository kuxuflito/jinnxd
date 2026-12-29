//! Native service dispatch over retained kernel session endpoints.

mod events;
mod hle;
#[cfg(test)]
mod hle_order_tests;
mod horizon;
#[cfg(test)]
mod horizon_tests;
mod read_only_sequence;
#[cfg(test)]
mod retirement_tests;
#[cfg(test)]
mod sdk_tests;
mod sm;
mod sm_client;
#[cfg(test)]
mod tests;
mod writable_region;
pub use events::HostedEventHandler;
pub use hle::{HleServerOwner, HleSmStartup, start_hle};
pub use read_only_sequence::ReceivingReadOnlySequence;
pub use sm::{
    CommonServerFactory, HostedService, KernelSmRegistry, SmKernelBackend, SmServiceFactory,
};
pub use sm_client::{SmClient, SmClientError};
pub use writable_region::ReceivingWritableRegion;

use crate::{
    KernelError, KernelReference, KernelRetirementOwner, Process, ProcessError, ProcessIdentity,
    ReadableEvent, Resource, ResourceLimit, SyncObject, ThreadId, WritableEvent, event_pair,
    ipc::{
        CommandBuffer, IpcError, IpcFailure, IpcFault, IpcFaultBacking, IpcThreadContext,
        ServerPort, ServerSession, SessionResource, session_pair,
    },
    references::{OwnedObject, RetirementContext},
};
use jinnxd_ipc::{
    BufferRange, CmifAlignment, DispatchOutcome, DomainPool, Message, Protocol, ReceiveEntry,
    ServiceFault, ServiceHost, ServiceObject, ServiceSession, SessionExport, WireError,
    prepare_hle_receive, write_hle_session_close_reply,
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

pub type SessionFactory = Arc<dyn Fn() -> ServiceObject + Send + Sync>;
/// Sends the SDK SM unregister request through the host's actual client session.
pub type ServiceUnregister =
    Arc<dyn Fn(jinnxd_ipc::sm::ServiceName) -> Result<u32, SmClientError> + Send + Sync>;

#[derive(Debug)]
pub enum HostedShutdownError {
    Thread(crate::HostedThreadError),
    Callback {
        process_id: u64,
        result: Box<crate::HostedCallbackResult>,
    },
    CallbackResultTaken {
        process_id: u64,
    },
    Service(ServiceFault),
    Sm(SmClientError),
}
impl From<crate::HostedThreadError> for HostedShutdownError {
    fn from(error: crate::HostedThreadError) -> Self {
        Self::Thread(error)
    }
}
impl From<KernelError> for HostedShutdownError {
    fn from(error: KernelError) -> Self {
        Self::Thread(error.into())
    }
}
impl From<ProcessError> for HostedShutdownError {
    fn from(error: ProcessError) -> Self {
        Self::Thread(error.into())
    }
}
impl From<ServiceFault> for HostedShutdownError {
    fn from(fault: ServiceFault) -> Self {
        Self::Service(fault)
    }
}
#[derive(Debug)]
pub enum HostedRunError {
    Thread(crate::HostedThreadError),
    Sm(SmClientError),
    Shutdown(HostedShutdownError),
    Service(ServiceFault),
    Dispatch(HostedFault),
    InvalidSelection(i32),
}
impl From<ServiceFault> for HostedRunError {
    fn from(fault: ServiceFault) -> Self {
        Self::Service(fault)
    }
}
impl From<crate::HostedThreadError> for HostedRunError {
    fn from(error: crate::HostedThreadError) -> Self {
        Self::Thread(error)
    }
}
impl From<SmClientError> for HostedRunError {
    fn from(error: SmClientError) -> Self {
        Self::Sm(error)
    }
}
impl From<HostedShutdownError> for HostedRunError {
    fn from(error: HostedShutdownError) -> Self {
        Self::Shutdown(error)
    }
}

#[derive(Clone, Copy)]
pub enum ServiceStorage {
    Hle {
        sm_server: bool,
    },
    Horizon {
        pointer_address: u64,
        pointer_size: u16,
        max_sessions: usize,
    },
}
impl ServiceStorage {
    fn pointer(self, index: usize) -> BufferRange {
        match self {
            Self::Hle { .. } => BufferRange {
                address: 0,
                size: 0x8000,
            },
            Self::Horizon {
                pointer_address,
                pointer_size,
                ..
            } => BufferRange {
                address: if pointer_size == 0 {
                    0
                } else {
                    pointer_address + index as u64 * u64::from(pointer_size)
                },
                size: u64::from(pointer_size),
            },
        }
    }
    fn profile(self) -> ServiceProfile {
        match self {
            Self::Hle { .. } => ServiceProfile::Hle,
            Self::Horizon { .. } => ServiceProfile::Horizon,
        }
    }
}
use jinnxd_ipc::ServiceProfile;

pub struct HostedOptions {
    pub storage: ServiceStorage,
    pub domain_entries: u32,
    pub max_domains: usize,
    pub ignore_missing: bool,
}
struct HostedSession {
    endpoint: Mutex<Option<Arc<ServerSession>>>,
    service: Mutex<Option<ServiceSession>>,
    index: usize,
}
struct ServiceBorrow<'a> {
    slot: &'a Mutex<Option<ServiceSession>>,
    value: Option<ServiceSession>,
}
impl HostedSession {
    fn borrow_service(&self) -> ServiceBorrow<'_> {
        let value = self.service.lock().unwrap().take();
        assert!(
            value.is_some(),
            "the worker owns one active service dispatch"
        );
        ServiceBorrow {
            slot: &self.service,
            value,
        }
    }
}
impl std::ops::Deref for ServiceBorrow<'_> {
    type Target = ServiceSession;
    fn deref(&self) -> &Self::Target {
        self.value.as_ref().unwrap()
    }
}
impl std::ops::DerefMut for ServiceBorrow<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.value.as_mut().unwrap()
    }
}
impl Drop for ServiceBorrow<'_> {
    fn drop(&mut self) {
        // Native service and retirement callbacks run without this mutex. The
        // worker keeps exclusive dispatch ownership and restores it on failure.
        *self.slot.lock().unwrap() = self.value.take();
    }
}
struct HostedPort {
    endpoint: Arc<ServerPort>,
    factory: SessionFactory,
    managed: Option<(jinnxd_ipc::sm::ServiceName, ServiceUnregister)>,
}
#[derive(Default, PartialEq, Eq)]
enum HleReadiness {
    #[default]
    Pending,
    Ready,
    Failed,
}
#[derive(Default)]
struct HleStartup {
    readiness: Mutex<HleReadiness>,
    changed: Condvar,
    pointer_address: AtomicU64,
    callback_started: AtomicBool,
}
#[derive(Default)]
struct HostState {
    sessions: BTreeMap<u32, Arc<HostedSession>>,
    ports: BTreeMap<u32, HostedPort>,
    /// HLE only: events the worker waits on, by server handle.
    events: BTreeMap<u32, events::HostedEvent>,
    slots: Vec<bool>,
    session_order: Vec<u32>,
    hle_session_positions: Vec<Option<u32>>,
    hle_free_session_positions: Vec<usize>,
    wait_order: Vec<u32>,
    port_order: Vec<u32>,
    retained_ipc_backings: Vec<Arc<IpcFaultBacking>>,
}

/// The process and thread are real kernel owners. The runtime worker waits on
/// `wait_handles`, then calls `process_ready` for the selected handle.
pub struct HostedServer {
    /// This server, for a service object that keeps kernel objects in its
    /// handle table beyond the request that created them.
    this: std::sync::Weak<HostedServer>,
    thread: IpcThreadContext,
    handles: Arc<crate::HandleTableLock>,
    resources: Arc<ResourceLimit>,
    creator: Arc<ProcessIdentity>,
    retirement_owner: Arc<KernelRetirementOwner>,
    boot_memory: Arc<crate::BootSharedMemory>,
    hle_startup: Option<Arc<HleStartup>>,
    options: HostedOptions,
    domain_pool: DomainPool,
    state: Mutex<HostState>,
    worker: Mutex<()>,
    hle_shutdown_started: AtomicBool,
    horizon_wait: Mutex<horizon::HorizonWait>,
    wake_read: ReadableEvent,
    wake: WritableEvent,
    wake_handle: Mutex<Option<u32>>,
}
#[derive(Debug)]
pub enum HostedFault {
    Retirement(Box<crate::KernelRetirementFault>),
    Kernel(KernelError),
    Transport(IpcFault),
    Wire(WireError),
    Service(ServiceFault),
    Thread(crate::HostedThreadError),
    Unsupported {
        protocol: Protocol,
        command_id: u32,
        request: Box<jinnxd_ipc::UnsupportedRequest>,
    },
}
#[derive(Debug)]
pub enum HostedOutcome {
    Awakened,
    /// A registered event's handler ran.
    EventHandled,
    Accepted(u32),
    ReplyPrepared,
    Replied,
    Closed,
    RemoteClosed,
    ReceiveFailed(KernelError),
    ContextChanged(u32),
    Rejected(u32),
    Fault(HostedFault),
}

impl HostedServer {
    pub fn new(
        process: &Process,
        thread_id: ThreadId,
        options: HostedOptions,
    ) -> Result<Arc<Self>, KernelError> {
        Self::new_with_startup(process, thread_id, options, None)
    }
    fn new_with_startup(
        process: &Process,
        thread_id: ThreadId,
        options: HostedOptions,
        startup: Option<Arc<HleStartup>>,
    ) -> Result<Arc<Self>, KernelError> {
        let slots = match options.storage {
            ServiceStorage::Hle { .. } => Vec::new(),
            ServiceStorage::Horizon {
                pointer_address,
                pointer_size,
                max_sessions,
            } => {
                let size = (max_sessions as u64)
                    .checked_mul(u64::from(pointer_size))
                    .ok_or(KernelError::InvalidSize)?;
                pointer_address
                    .checked_add(size)
                    .ok_or(KernelError::InvalidAddress)?;
                vec![false; max_sessions]
            }
        };
        let slot = process
            .threads
            .lock()
            .unwrap()
            .get(&thread_id)
            .and_then(std::sync::Weak::upgrade)
            .ok_or(KernelError::InvalidHandle)?;
        let thread = process.ipc_thread_context(&slot.thread)?;
        let (wake_read, wake) = event_pair(process.scheduler.wake());
        let server = Arc::new_cyclic(|this| Self {
            this: this.clone(),
            thread,
            handles: process.handles.clone(),
            resources: process.resources.resource_limit.clone(),
            creator: process.identity(),
            retirement_owner: process.kernel.retirement_owner.clone(),
            boot_memory: process.kernel.boot_memory.clone(),
            hle_startup: (options.storage.profile() == ServiceProfile::Hle)
                .then(|| startup.unwrap_or_else(|| Arc::new(HleStartup::default()))),
            domain_pool: DomainPool::new(options.domain_entries, options.max_domains),
            options,
            state: Mutex::new(HostState {
                slots,
                ..HostState::default()
            }),
            worker: Mutex::new(()),
            hle_shutdown_started: AtomicBool::new(false),
            horizon_wait: Mutex::new(horizon::HorizonWait::default()),
            wake_read,
            wake,
            wake_handle: Mutex::new(None),
        });
        Ok(server)
    }
    /// This server, without keeping it alive. Port factories, service objects
    /// and whatever else the server owns must hold it this way: a strong
    /// reference from them would never let the server and its process go.
    pub fn downgrade(&self) -> std::sync::Weak<HostedServer> {
        self.this.clone()
    }
    pub fn profile(&self) -> ServiceProfile {
        self.options.storage.profile()
    }
    pub fn boot_memory(&self) -> &crate::BootSharedMemory {
        &self.boot_memory
    }
    /// Receiving process, used when the request has no PID descriptor.
    pub fn process_id(&self) -> u64 {
        self.creator.id
    }
    /// A tracked HLE read of the receiving process's mapped alias.
    /// Raw parcel and application-data spans keep their untracked IPC read path.
    pub fn read_tracked(&self, address: u64, output: &mut [u8]) -> Result<(), ServiceFault> {
        use jinnxd_memory::GuestMemory;
        self.thread
            .process
            .memory
            .cpu_view()
            .read(address, output)
            .map_err(|_| kernel_fault(KernelError::InvalidMemoryState))
    }
    /// Inserts a server-side handle. The response's copy descriptor subsequently
    /// retains a separate handle in the client process.
    pub fn export_readable_event(&self, event: &ReadableEvent) -> Result<u32, KernelError> {
        self.handles.lock().unwrap().insert(Arc::new(event.clone()))
    }
    pub fn export_writable_event(&self, event: &WritableEvent) -> Result<u32, KernelError> {
        self.handles.lock().unwrap().insert(Arc::new(event.clone()))
    }
    pub fn export_shared_memory(
        &self,
        memory: Arc<crate::SharedMemory>,
    ) -> Result<u32, KernelError> {
        self.handles.lock().unwrap().insert(memory)
    }
    /// Inserts a server-side handle to a transfer memory object owned by the kernel,
    /// such as the boot applet capture buffer.
    pub fn export_transfer_memory(
        &self,
        memory: Arc<crate::TransferMemory>,
    ) -> Result<u32, KernelError> {
        self.handles.lock().unwrap().insert(memory)
    }
    pub fn export_process(&self, process: Arc<ProcessIdentity>) -> Result<u32, KernelError> {
        self.handles.lock().unwrap().insert(process)
    }
    pub fn process_from_handle(&self, handle: u32) -> Option<Arc<ProcessIdentity>> {
        self.handles.lock().unwrap().get_typed(handle)
    }
    pub fn code_memory_from_handle(&self, handle: u32) -> Option<Arc<crate::CodeMemory>> {
        self.handles.lock().unwrap().get_typed(handle)
    }
    /// Executes on the currently bound receiving thread, retaining its TLS and scheduler owner.
    pub fn call_guest(
        &self,
        entry: u64,
        arguments: &[u64],
        traps: &[u64],
        callback: &mut dyn FnMut(usize, u64) -> Result<u64, ServiceFault>,
    ) -> Result<u64, ServiceFault> {
        let caller = crate::current_retirement_caller()
            .ok_or(ServiceFault::Sm(jinnxd_ipc::sm::SmHostFault::MissingHost))?;
        caller.call_guest(&self.thread, entry, arguments, traps, callback)
    }
    pub fn readable_event_from_handle(&self, handle: u32) -> Option<Arc<ReadableEvent>> {
        self.handles.lock().unwrap().get_typed(handle)
    }
    pub fn writable_event_from_handle(&self, handle: u32) -> Option<Arc<WritableEvent>> {
        self.handles.lock().unwrap().get_typed(handle)
    }
    /// Looks up a received transfer memory without retaining the handle.
    /// Callers that consume the memory close the handle through `close_handle`.
    pub fn transfer_memory_from_handle(&self, handle: u32) -> Option<Arc<crate::TransferMemory>> {
        self.handles.lock().unwrap().get_typed(handle)
    }
    /// Checks an unused SDK span in this receiving process without copying its bytes.
    /// Empty spans skip translation, matching the receiver's base memory manager.
    /// Callers keep their own size conversion; later reads/writes must validate
    /// again because this synchronous check does not retain or authorize a view.
    pub fn validate_memory_range(&self, address: u64, size: u64) -> Result<(), ServiceFault> {
        self.thread
            .process
            .memory
            .ipc_validate_range(address, size)
            .map_err(kernel_fault)
    }
    /// Acquires a writable view using this receiving process's base memory policy.
    /// Direct writes retain the acquired physical backing. Fragmented views stage
    /// bytes and write to the current virtual mapping only on explicit commit.
    /// Callers keep their own size conversion and disposal/error ordering.
    pub fn acquire_writable_region(
        &self,
        address: u64,
        size: usize,
    ) -> Result<ReceivingWritableRegion, ServiceFault> {
        ReceivingWritableRegion::acquire(&self.thread.process.memory, address, size)
    }
    /// Borrows only contiguous physical storage. Callers can retain their own
    /// fallback buffer when this returns None; no staging allocation is made.
    pub fn try_acquire_writable_region(
        &self,
        address: u64,
        size: usize,
    ) -> Option<ReceivingWritableRegion> {
        ReceivingWritableRegion::try_acquire(&self.thread.process.memory, address, size)
    }
    /// Writes the acquired bytes to the current receiving VA with tracking. A
    /// direct region still mapped at that VA only signals tracking; any other
    /// direct target copies through a snapshot that preserves physical aliases.
    pub fn write_region(
        &self,
        address: u64,
        region: &ReceivingWritableRegion,
    ) -> Result<(), ServiceFault> {
        region.copy_to(&self.thread.process.memory, address)
    }
    /// Retains input physical runs while keeping their bytes live across alias writes.
    /// Empty sequences skip address translation, matching base memory acquisition.
    pub fn acquire_read_only_sequence(
        &self,
        address: u64,
        size: usize,
    ) -> Result<ReceivingReadOnlySequence, ServiceFault> {
        ReceivingReadOnlySequence::acquire(&self.thread.process.memory, address, size)
    }
    /// Invokes Break on the currently executing receiving service thread.
    pub fn break_current_process(&self, reason: u64) -> Result<(), ServiceFault> {
        let caller = crate::current_retirement_caller()
            .ok_or(ServiceFault::Sm(jinnxd_ipc::sm::SmHostFault::MissingHost))?;
        caller
            .break_current(&self.thread, reason)
            .map_err(|error| ServiceFault::Native(Box::new(error)))
    }
    /// Sleeps the active receiving thread; its termination ends the sleep.
    pub fn sleep_current_thread(&self, timeout: i64) -> Result<(), ServiceFault> {
        let caller = crate::runtime::current_retirement_caller()
            .ok_or(ServiceFault::Sm(jinnxd_ipc::sm::SmHostFault::MissingHost))?;
        caller
            .sleep_current(&self.thread, timeout)
            .map_err(|error| ServiceFault::Native(Box::new(error)))
    }
    /// Closes a received copy handle through the normal counted retirement path.
    pub fn close_handle(&self, handle: u32) -> Result<(), ServiceFault> {
        self.remove_handle(handle)
    }
    fn pointer(&self, index: usize) -> BufferRange {
        let mut pointer = self.options.storage.pointer(index);
        if let Some(startup) = &self.hle_startup {
            pointer.address = startup.pointer_address.load(Ordering::Acquire);
        }
        pointer
    }
    fn mark_hle_ready(&self) {
        let startup = self.hle_startup.as_ref().unwrap();
        startup.callback_started.store(true, Ordering::Release);
        *startup.readiness.lock().unwrap() = HleReadiness::Ready;
        startup.changed.notify_all();
    }
    fn wait_hle_ready(&self) {
        if let Some(startup) = &self.hle_startup {
            let mut readiness = startup.readiness.lock().unwrap();
            while *readiness != HleReadiness::Ready {
                readiness = startup.changed.wait(readiness).unwrap();
            }
        }
    }
    fn initialize_hle_heap(&self, address: u64) -> Result<(), KernelError> {
        self.hle_startup
            .as_ref()
            .ok_or(KernelError::InvalidState)?
            .pointer_address
            .store(address, Ordering::Release);
        self.reset_receive(self.pointer(0))
    }
    /// Called after the SM named port has been installed, when present.
    pub fn startup_hle(
        &self,
        thread: &mut crate::HostedThread,
    ) -> Result<(), crate::HostedThreadError> {
        if self.profile() != ServiceProfile::Hle {
            return Err(KernelError::InvalidState.into());
        }
        self.initialize_hle_wake();
        // Session registration can publish after this point, before heap/TLS setup.
        self.mark_hle_ready();
        let reply = thread.call(crate::SvcCall::SetHeapSize { size: 0x200000 })?;
        // The HLE server ignores the result and uses the syscall's output address.
        self.initialize_hle_heap(reply.outputs[0])?;
        Ok(())
    }
    fn initialize_hle_wake(&self) {
        let mut wake = self.wake_handle.lock().unwrap();
        if wake.is_none() {
            *wake = Some(
                self.handles
                    .lock()
                    .unwrap()
                    .insert(Arc::new(self.wake_read.clone()))
                    .unwrap_or(0),
            );
        }
    }
    pub fn new_session(&self, object: ServiceObject) -> ServiceSession {
        let mut session = ServiceSession::new(
            object,
            self.profile(),
            self.pointer(0),
            self.domain_pool.clone(),
        );
        session.ignore_missing = self.options.ignore_missing;
        session
    }
    pub fn add_port(
        &self,
        endpoint: Arc<ServerPort>,
        factory: SessionFactory,
    ) -> Result<u32, KernelError> {
        let handle = self.handles.lock().unwrap().insert(endpoint.clone())?;
        self.register_port(handle, factory)?;
        Ok(handle)
    }
    /// Registers a caller-owned port handle without generating another handle.
    pub fn register_port(&self, handle: u32, factory: SessionFactory) -> Result<(), KernelError> {
        self.register_port_inner(handle, factory, None)
    }
    pub fn register_managed_port(
        &self,
        handle: u32,
        name: jinnxd_ipc::sm::ServiceName,
        factory: SessionFactory,
        unregister: ServiceUnregister,
    ) -> Result<(), KernelError> {
        if self.profile() != ServiceProfile::Horizon {
            return Err(KernelError::InvalidCombination);
        }
        self.register_port_inner(handle, factory, Some((name, unregister)))
    }
    fn register_port_inner(
        &self,
        handle: u32,
        factory: SessionFactory,
        managed: Option<(jinnxd_ipc::sm::ServiceName, ServiceUnregister)>,
    ) -> Result<(), KernelError> {
        let endpoint = self
            .handles
            .lock()
            .unwrap()
            .get_typed::<ServerPort>(handle)
            .ok_or(KernelError::InvalidHandle)?;
        let mut state = self.state.lock().unwrap();
        if state.ports.contains_key(&handle) {
            return Err(KernelError::InvalidState);
        }
        state.ports.insert(
            handle,
            HostedPort {
                endpoint,
                factory,
                managed,
            },
        );
        state.port_order.push(handle);
        if self.profile() == ServiceProfile::Horizon {
            state.wait_order.push(handle);
        }
        Ok(())
    }
    fn publish(
        &self,
        handle: u32,
        endpoint: Option<Arc<ServerSession>>,
        mut service: ServiceSession,
        kind: SessionExport,
    ) -> Result<(), u32> {
        let mut state = self.state.lock().unwrap();
        if service.profile != self.profile() {
            return Err(KernelError::InvalidCombination.result_code());
        }
        if state.sessions.contains_key(&handle) && kind == SessionExport::Object {
            return Err(KernelError::InvalidState.result_code());
        }
        let index = match self.options.storage {
            ServiceStorage::Hle { .. } => {
                if let Some(session) = state.sessions.get(&handle) {
                    session.index
                } else {
                    // HLE traversal reuses the most recently removed position.
                    let index = state.hle_free_session_positions.pop().unwrap_or_else(|| {
                        state.hle_session_positions.push(None);
                        state.hle_session_positions.len() - 1
                    });
                    state.hle_session_positions[index] = Some(handle);
                    index
                }
            }
            ServiceStorage::Horizon { .. } => {
                let index = state
                    .slots
                    .iter()
                    .position(|used| !used)
                    .ok_or(jinnxd_ipc::result::hipc::OUT_OF_SESSION_MEMORY)?;
                state.slots[index] = true;
                index
            }
        };
        service.pointer_buffer = self.pointer(index);
        if self.profile() == ServiceProfile::Horizon {
            state.session_order.push(handle);
            state.wait_order.push(handle);
        }
        state.sessions.insert(
            handle,
            Arc::new(HostedSession {
                endpoint: Mutex::new(endpoint),
                service: Mutex::new(Some(service)),
                index,
            }),
        );
        drop(state);
        if self.profile() == ServiceProfile::Horizon {
            self.notify_horizon();
        }
        Ok(())
    }
    pub fn add_session(
        &self,
        endpoint: Arc<ServerSession>,
        service: ServiceSession,
    ) -> Result<u32, ServiceFault> {
        self.wait_hle_ready();
        let handle = self
            .handles
            .lock()
            .unwrap()
            .insert(endpoint.clone())
            .map_err(kernel_fault)?;
        if let Err(error) = self.publish(handle, Some(endpoint), service, SessionExport::Object) {
            self.remove_handle(handle)?;
            return Err(ServiceFault::Host(error));
        }
        if self.profile() == ServiceProfile::Hle {
            self.wake.signal();
        }
        Ok(handle)
    }
    fn add_hle_session(
        &self,
        endpoint: Arc<ServerSession>,
        service: ServiceSession,
    ) -> Result<u32, ServiceFault> {
        if self.profile() != ServiceProfile::Hle {
            return Err(kernel_fault(KernelError::InvalidCombination));
        }
        self.wait_hle_ready();
        let generated = self.handles.lock().unwrap().insert(endpoint.clone());
        let (handle, endpoint) = match generated {
            Ok(handle) => (handle, Some(endpoint)),
            Err(_) => (0, None),
        };
        self.publish(handle, endpoint, service, SessionExport::Object)
            .map_err(ServiceFault::Host)?;
        self.wake.signal();
        Ok(handle)
    }
    fn remove_handle(&self, handle: u32) -> Result<(), ServiceFault> {
        let object = self.handles.lock().unwrap().remove(handle);
        if let Some(object) = object {
            self.retirement(object)?;
        }
        Ok(())
    }
    pub fn wait_handles(&self) -> Result<Vec<(u32, Arc<SyncObject>)>, KernelError> {
        let state = self.state.lock().unwrap();
        if self.profile() == ServiceProfile::Horizon {
            return Ok(state
                .wait_order
                .iter()
                .map(|handle| {
                    let source = if let Some(port) = state.ports.get(handle) {
                        port.endpoint.readiness()
                    } else {
                        state
                            .sessions
                            .get(handle)
                            .unwrap()
                            .endpoint
                            .lock()
                            .unwrap()
                            .as_ref()
                            .unwrap()
                            .readiness()
                    };
                    (*handle, source)
                })
                .collect());
        }
        let wake_handle = *self.wake_handle.lock().unwrap();
        let handles = self.handles.lock().unwrap();
        if self.profile() == ServiceProfile::Hle && wake_handle.is_none() {
            return Err(KernelError::InvalidState);
        }
        if wake_handle.is_some_and(|handle| handles.get(handle).is_none())
            || state
                .ports
                .keys()
                .any(|handle| handles.get(*handle).is_none())
            || state
                .sessions
                .keys()
                .any(|handle| handles.get(*handle).is_none())
        {
            return Err(KernelError::InvalidHandle);
        }
        drop(handles);
        if state
            .sessions
            .values()
            .any(|session| session.endpoint.lock().unwrap().is_none())
        {
            return Err(KernelError::InvalidHandle);
        }
        Ok(wake_handle
            .into_iter()
            .map(|handle| (handle, self.wake_read.wait_source()))
            .chain(
                state
                    .ports
                    .iter()
                    .map(|(handle, port)| (*handle, port.endpoint.readiness())),
            )
            .chain(
                state
                    .events
                    .iter()
                    .map(|(handle, event)| (*handle, event.wait_source())),
            )
            .chain(state.hle_session_positions.iter().flatten().map(|handle| {
                let session = state.sessions.get(handle).unwrap();
                (
                    *handle,
                    session
                        .endpoint
                        .lock()
                        .unwrap()
                        .as_ref()
                        .unwrap()
                        .readiness(),
                )
            }))
            .collect())
    }
    pub fn scheduler_wake(&self) -> crate::SchedulerWake {
        self.wake.0.wake().clone()
    }

    pub fn wake_source(&self) -> Arc<SyncObject> {
        self.wake_read.wait_source()
    }
    /// The handles the HLE worker waits on: the wake event, the ports, the
    /// registered events and the sessions, with the index of the last handle
    /// before the sessions.
    fn hle_wait_handles(&self) -> Result<(Vec<u32>, usize), ServiceFault> {
        if self.profile() != ServiceProfile::Hle {
            return Err(kernel_fault(KernelError::InvalidState));
        }
        let wake = self.wake_handle.lock().unwrap().unwrap_or(0);
        let state = self.state.lock().unwrap();
        // The syscall validates these handles. The HLE server still snapshots zero
        // and closed allocation outputs and ignores ordinary result failures.
        let handles = std::iter::once(wake)
            .chain(state.ports.keys().copied())
            .chain(state.events.keys().copied())
            .chain(state.hle_session_positions.iter().flatten().copied())
            .collect();
        Ok((handles, state.ports.len() + state.events.len()))
    }
    fn hle_nonrequest_result(&self, handle: Option<u32>, result: u32) -> Result<(), ServiceFault> {
        let _worker = self.worker.lock().unwrap();
        if result == KernelError::PortRemoteClosed.result_code()
            && matches!(
                self.options.storage,
                ServiceStorage::Hle { sm_server: true }
            )
            && let Some(handle) = handle
        {
            self.close_session(handle)?;
        }
        self.reset_receive(self.pointer(0)).map_err(kernel_fault)
    }
    /// Runs the HLE server's callback body. The runtime invokes the thread callback
    /// tail only after this method returns normally.
    pub fn run_hle(&self, thread: &mut crate::HostedThread) -> Result<(), HostedRunError> {
        match self.startup_hle(thread) {
            Ok(()) => {}
            // Termination before the loop starts leaves no request to finish.
            Err(crate::HostedThreadError::Terminated) => return Ok(()),
            Err(error) => return Err(error.into()),
        }
        let mut reply_target = 0;
        loop {
            let (handles, last_before_sessions) = self.hle_wait_handles()?;
            let reply = match thread.reply_and_receive_handles(&handles, reply_target, -1) {
                Ok(reply) => reply,
                // A stop that comes while a request is being served refuses
                // the next wait; it ends the loop like a stop seen after one.
                Err(crate::HostedThreadError::Terminated) => break,
                Err(error) => return Err(error.into()),
            };
            // ReplyAndReceive has already sent the prior reply and copied the
            // next request. Post-syscall processing precedes dispatch.
            thread.post_syscall()?;
            if !thread.running() {
                break;
            }
            reply_target = 0;
            let index = reply.outputs[0] as i32;
            let selected = (index >= 0)
                .then(|| handles.get(index as usize).copied())
                .flatten();
            if reply.result == 0 {
                let handle = selected.ok_or(HostedRunError::InvalidSelection(index))?;
                let outcome = self.serve_selected(handle, index as usize, last_before_sessions)?;
                match outcome {
                    HostedOutcome::ReplyPrepared => reply_target = handle as i32,
                    HostedOutcome::Fault(fault) => return Err(HostedRunError::Dispatch(fault)),
                    _ => {}
                }
            } else {
                self.hle_nonrequest_result(selected, reply.result as u32)?;
            }
        }
        self.shutdown_hle()?;
        Ok(())
    }
    /// Serves the handle `ReplyAndReceive` selected at `index` of
    /// `hle_wait_handles`: a session whose request it received when the
    /// index is past `last_before_sessions`, otherwise the wake event, a port
    /// or a registered event.
    fn serve_selected(
        &self,
        handle: u32,
        index: usize,
        last_before_sessions: usize,
    ) -> Result<HostedOutcome, HostedRunError> {
        Ok(if index > last_before_sessions {
            self.process_received_hle(handle)?
        } else {
            self.process_ready(handle)?
        })
    }
    pub fn process_wake(&self) -> Result<(), KernelError> {
        let _worker = self.worker.lock().unwrap();
        self.process_wake_inner()
    }
    fn process_wake_inner(&self) -> Result<(), KernelError> {
        self.wake_read.clear();
        if self.profile() == ServiceProfile::Hle {
            self.reset_receive(self.pointer(0))?;
        }
        Ok(())
    }
    pub fn session_handles(&self) -> Vec<u32> {
        let state = self.state.lock().unwrap();
        if self.profile() == ServiceProfile::Horizon {
            state.session_order.clone()
        } else {
            state
                .hle_session_positions
                .iter()
                .flatten()
                .copied()
                .collect()
        }
    }
    fn register_session_wait(&self, handle: u32) {
        if self.profile() == ServiceProfile::Horizon {
            self.state.lock().unwrap().wait_order.push(handle);
            self.notify_horizon();
        }
    }
    fn close_session(&self, handle: u32) -> Result<(), ServiceFault> {
        let session = self.state.lock().unwrap().sessions.get(&handle).cloned();
        let Some(session) = session else {
            // The HLE server closes wake and port handles, which have no session entry, here too.
            if self.profile() == ServiceProfile::Hle {
                self.remove_handle(handle)?;
            }
            return Ok(());
        };
        // As on the console, the server session handle closes last: a client sees
        // the session end only after the server has closed its object and record.
        if self.profile() == ServiceProfile::Hle {
            let detached = {
                let mut state = self.state.lock().unwrap();
                let detached = state.sessions.remove(&handle);
                if let Some(session) = &detached {
                    state.hle_session_positions[session.index] = None;
                    state.hle_free_session_positions.push(session.index);
                }
                detached
            };
            drop(detached);
            let endpoint = session.endpoint.lock().unwrap().take();
            drop(endpoint);
            // A failed close still ends the detached session; its fault takes
            // precedence over a failure to retire the handle.
            let closed = session.borrow_service().close();
            let removed = self.remove_handle(handle);
            return closed.and(removed);
        }
        session.borrow_service().close()?;
        let detached = {
            let mut state = self.state.lock().unwrap();
            state.slots[session.index] = false;
            state.session_order.retain(|entry| *entry != handle);
            state.wait_order.retain(|entry| *entry != handle);
            state.sessions.remove(&handle)
        };
        self.remove_handle(handle)?;
        drop(detached);
        Ok(())
    }
    fn reset_receive(&self, pointer: BufferRange) -> Result<(), KernelError> {
        let mut bytes = [0; 16];
        if pointer.address != 0 || self.profile() == ServiceProfile::Hle {
            bytes[4..8].copy_from_slice(&(2u32 << 10).to_le_bytes());
            bytes[8..].copy_from_slice(
                &(pointer.address | ((pointer.size as u16 as u64) << 48)).to_le_bytes(),
            );
        }
        self.thread
            .process
            .memory
            .ipc_write(self.thread.tls_address, &bytes)
    }
    pub fn process_ready(&self, handle: u32) -> Result<HostedOutcome, ServiceFault> {
        let _worker = self.worker.lock().unwrap();
        let selected_port = if self.profile() == ServiceProfile::Horizon {
            let mut state = self.state.lock().unwrap();
            state.wait_order.retain(|entry| *entry != handle);
            state.ports.contains_key(&handle)
        } else {
            false
        };
        let outcome = self.process_ready_inner(handle);
        // Horizon always registers a selected port again, including failures.
        if selected_port {
            self.state.lock().unwrap().wait_order.push(handle);
            self.notify_horizon();
        }
        outcome
    }
    fn process_ready_inner(&self, handle: u32) -> Result<HostedOutcome, ServiceFault> {
        if *self.wake_handle.lock().unwrap() == Some(handle) {
            self.process_wake_inner().map_err(kernel_fault)?;
            return Ok(HostedOutcome::Awakened);
        }
        if let Some(outcome) = self.process_event(handle) {
            return outcome;
        }
        let port = self
            .state
            .lock()
            .unwrap()
            .ports
            .get(&handle)
            .map(|port| (port.endpoint.clone(), port.factory.clone()));
        if let Some((port, factory)) = port {
            // Reserve before accepting, so handle exhaustion leaves the queue.
            let reservation = self.handles.lock().unwrap().reserve();
            let reserved = match reservation {
                Ok(reserved) => reserved,
                Err(error) => {
                    if self.profile() == ServiceProfile::Hle {
                        self.reset_receive(self.pointer(0)).map_err(kernel_fault)?;
                    }
                    return Ok(HostedOutcome::ReceiveFailed(error));
                }
            };
            let accepted = match port.accept() {
                Ok(accepted) => accepted,
                Err(error) => {
                    self.handles
                        .lock()
                        .unwrap()
                        .cancel(reserved)
                        .map_err(kernel_fault)?;
                    if self.profile() == ServiceProfile::Hle {
                        self.reset_receive(self.pointer(0)).map_err(kernel_fault)?;
                    }
                    return Ok(HostedOutcome::ReceiveFailed(error));
                }
            };
            let endpoint = accepted
                .get_typed::<ServerSession>()
                .ok_or_else(|| kernel_fault(KernelError::InvalidHandle))?;
            self.handles
                .lock()
                .unwrap()
                .commit(reserved, accepted.backing())
                .map_err(kernel_fault)?;
            self.retirement(accepted)?;
            if let Err(error) = self.publish(
                reserved,
                Some(endpoint),
                self.new_session(factory()),
                SessionExport::Object,
            ) {
                self.remove_handle(reserved)?;
                return Ok(HostedOutcome::Rejected(error));
            }
            if self.profile() == ServiceProfile::Hle {
                self.reset_receive(self.pointer(0)).map_err(kernel_fault)?;
            }
            return Ok(HostedOutcome::Accepted(reserved));
        }
        let session = self
            .state
            .lock()
            .unwrap()
            .sessions
            .get(&handle)
            .cloned()
            .ok_or_else(|| kernel_fault(KernelError::InvalidHandle))?;
        let endpoint = session
            .endpoint
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| kernel_fault(KernelError::InvalidHandle))?;
        let pointer = {
            let mut service = session.borrow_service();
            if self.profile() == ServiceProfile::Hle {
                service.pointer_buffer = self.pointer(0);
            }
            service.pointer_buffer
        };
        if self.profile() == ServiceProfile::Horizon {
            self.reset_receive(pointer).map_err(kernel_fault)?;
        }
        let command = CommandBuffer::tls(self.thread.tls_address);
        if let Err(fault) = self.finish_transport(endpoint.receive(&self.thread, command)) {
            let error = match fault {
                HostedFault::Kernel(error) => error,
                fault => return Ok(HostedOutcome::Fault(fault)),
            };
            if error == KernelError::PortRemoteClosed {
                if matches!(
                    self.options.storage,
                    ServiceStorage::Horizon { .. }
                        | ServiceStorage::Hle {
                            sm_server: true,
                            ..
                        }
                ) {
                    drop(endpoint);
                    self.close_session(handle)?;
                }
                if self.profile() == ServiceProfile::Hle {
                    self.reset_receive(pointer).map_err(kernel_fault)?;
                }
                return Ok(HostedOutcome::RemoteClosed);
            }
            if self.profile() == ServiceProfile::Hle {
                self.reset_receive(pointer).map_err(kernel_fault)?;
                return Ok(HostedOutcome::ReceiveFailed(error));
            }
            return Ok(HostedOutcome::ReceiveFailed(error));
        }
        self.dispatch_received(handle, session, endpoint, pointer, false)
    }
    /// Dispatches TLS after the HLE worker's ReplyAndReceive and post-syscall hook.
    pub fn process_received_hle(&self, handle: u32) -> Result<HostedOutcome, ServiceFault> {
        if self.profile() != ServiceProfile::Hle {
            return Err(kernel_fault(KernelError::InvalidState));
        }
        let _worker = self.worker.lock().unwrap();
        let session = self
            .state
            .lock()
            .unwrap()
            .sessions
            .get(&handle)
            .cloned()
            .ok_or_else(|| kernel_fault(KernelError::InvalidHandle))?;
        let endpoint = session
            .endpoint
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| kernel_fault(KernelError::InvalidHandle))?;
        let pointer = self.pointer(0);
        session.borrow_service().pointer_buffer = pointer;
        self.dispatch_received(handle, session, endpoint, pointer, true)
    }
    fn dispatch_received(
        &self,
        handle: u32,
        session: Arc<HostedSession>,
        endpoint: Arc<ServerSession>,
        pointer: BufferRange,
        defer_reply: bool,
    ) -> Result<HostedOutcome, ServiceFault> {
        let command = CommandBuffer::tls(self.thread.tls_address);
        let mut input = [0; 0x100];
        self.thread
            .process
            .memory
            .ipc_read(command.address, &mut input)
            .map_err(kernel_fault)?;
        let message = match Message::decode(&input) {
            Ok(message) => message,
            Err(error) => {
                if self.profile() == ServiceProfile::Horizon {
                    self.close_session(handle)?;
                    return Ok(HostedOutcome::Rejected(
                        jinnxd_ipc::result::hipc::INVALID_REQUEST_SIZE,
                    ));
                }
                return Ok(HostedOutcome::Fault(HostedFault::Wire(error)));
            }
        };
        let alignment = if self.profile() == ServiceProfile::Hle {
            CmifAlignment::AbsoluteAddress(command.address)
        } else {
            CmifAlignment::MessageStart
        };
        if self.profile() == ServiceProfile::Hle && matches!(message.command_type(), 2 | 15) {
            let prepared = match prepare_hle_receive(&message, alignment, pointer.address) {
                Ok(prepared) => prepared,
                Err(_) => {
                    return Ok(HostedOutcome::Fault(HostedFault::Service(
                        ServiceFault::MalformedReceiveList,
                    )));
                }
            };
            drop(endpoint);
            self.close_session(handle)?;
            let mut output = [0; 0x100];
            let length = match write_hle_session_close_reply(
                &mut output,
                command.address,
                &prepared.reply_pointers,
                ReceiveEntry {
                    address: pointer.address,
                    size: pointer.size as u16,
                },
            ) {
                Ok(length) => length,
                Err(error) => return Ok(HostedOutcome::Fault(HostedFault::Wire(error))),
            };
            self.thread
                .process
                .memory
                .ipc_write(command.address, &output[..length])
                .map_err(kernel_fault)?;
            return Ok(HostedOutcome::Closed);
        }
        let outcome =
            session
                .borrow_service()
                .dispatch(&message, alignment, &mut SessionHost(self));
        match outcome {
            DispatchOutcome::Reply(response) => {
                let mut output = [0; 0x100];
                let length = match response.encode(&mut output, command.address) {
                    Ok(length) => length,
                    Err(error) => return Ok(HostedOutcome::Fault(HostedFault::Wire(error))),
                };
                self.thread
                    .process
                    .memory
                    .ipc_write(command.address, &output[..length])
                    .map_err(kernel_fault)?;
                if defer_reply {
                    return Ok(HostedOutcome::ReplyPrepared);
                }
                match self.finish_transport(endpoint.reply(&self.thread, command)) {
                    Ok(()) => {
                        self.register_session_wait(handle);
                        Ok(HostedOutcome::Replied)
                    }
                    Err(fault) => {
                        let error = match fault {
                            HostedFault::Kernel(error) => error,
                            fault => return Ok(HostedOutcome::Fault(fault)),
                        };
                        if self.profile() == ServiceProfile::Horizon {
                            if matches!(
                                error,
                                KernelError::PortRemoteClosed | KernelError::TimedOut
                            ) {
                                self.register_session_wait(handle);
                                return Ok(HostedOutcome::Replied);
                            }
                            return Ok(HostedOutcome::Fault(HostedFault::Kernel(error)));
                        }
                        // Preserve the SM nonrequest remote-close policy and
                        // restore the receive header after a failed reply.
                        let wake_handle = *self.wake_handle.lock().unwrap();
                        if error == KernelError::PortRemoteClosed
                            && matches!(
                                self.options.storage,
                                ServiceStorage::Hle {
                                    sm_server: true,
                                    ..
                                }
                            )
                            && let Some(wake) = wake_handle
                        {
                            self.close_session(wake)?;
                        }
                        self.reset_receive(pointer).map_err(kernel_fault)?;
                        Ok(HostedOutcome::ReceiveFailed(error))
                    }
                }
            }
            DispatchOutcome::Closed => {
                drop(endpoint);
                self.close_session(handle)?;
                Ok(HostedOutcome::Closed)
            }
            DispatchOutcome::Rejected(result) => {
                if self.profile() == ServiceProfile::Horizon {
                    if log::log_enabled!(target: "KernelIpc", log::Level::Warn) {
                        log::warn!(target: "KernelIpc", "ProcessRequest: Request processing returned error {}", jinnxd_ipc::result::horizon_text(result));
                    }
                    self.close_session(handle)?;
                }
                Ok(HostedOutcome::Rejected(result))
            }
            DispatchOutcome::ContextChanged(result) => {
                let description = result >> 9;
                if (801..810).contains(&description) || (811..820).contains(&description) {
                    Ok(HostedOutcome::Fault(HostedFault::Service(
                        ServiceFault::Host(result),
                    )))
                } else {
                    Ok(HostedOutcome::ContextChanged(result))
                }
            }
            DispatchOutcome::Unsupported {
                protocol,
                command_id,
                request,
            } => Ok(HostedOutcome::Fault(HostedFault::Unsupported {
                protocol,
                command_id,
                request,
            })),
            DispatchOutcome::Fault(fault) => Ok(HostedOutcome::Fault(HostedFault::Service(fault))),
        }
    }
    fn transport_kernel(&self, error: IpcError) -> Result<KernelError, HostedFault> {
        match error {
            IpcError::ResourceWait(error) => Err(HostedFault::Service(ServiceFault::Native(error))),
            IpcError::Kernel(error) => Ok(error),
            IpcError::Fault(fault) => Err(HostedFault::Transport(fault)),
            IpcError::Retirement(fault) => Err(HostedFault::Retirement(fault)),
        }
    }
    fn finish_transport(&self, result: Result<(), IpcFailure>) -> Result<(), HostedFault> {
        match result {
            Ok(()) => Ok(()),
            Err(failure) => {
                if let IpcError::Kernel(error) = failure.error {
                    return Err(HostedFault::Kernel(error));
                }
                if let Some(backing) = failure.backing {
                    self.state
                        .lock()
                        .unwrap()
                        .retained_ipc_backings
                        .push(backing);
                }
                Err(match self.transport_kernel(failure.error) {
                    Ok(error) => HostedFault::Kernel(error),
                    Err(fault) => fault,
                })
            }
        }
    }
    fn retirement(&self, owner: OwnedObject) -> Result<(), ServiceFault> {
        let result = if let Some(caller) = crate::current_retirement_caller() {
            caller
                .release(owner)
                .map_err(|error| ServiceFault::Native(Box::new(error)))?
        } else {
            owner.release(&RetirementContext::native())
        };
        result.map_err(|fault| ServiceFault::Native(Box::new(ProcessError::from(fault))))
    }
    fn create_session(&self) -> Result<(u32, u32, Arc<ServerSession>), ServiceFault> {
        let reservation =
            self.resources
                .reserve(Resource::Session, 1)
                .map_err(|error| match error {
                    ProcessError::Kernel(error) => ServiceFault::Host(error.result_code()),
                    error => ServiceFault::Native(Box::new(error)),
                })?;
        let resource = SessionResource::reserved(
            self.creator.clone(),
            reservation,
            self.retirement_owner.clone(),
        );
        let (server, client) = session_pair(&self.scheduler_wake(), Some(resource));
        let server_initial = KernelReference::initial(server.clone());
        let client_initial = KernelReference::initial(client.clone());
        let server_handle = self.handles.lock().unwrap().insert(server.clone());
        let result = match server_handle {
            Ok(server_handle) => {
                let client_handle = self.handles.lock().unwrap().insert(client.clone());
                match client_handle {
                    Ok(client_handle) => Ok((server_handle, client_handle, server)),
                    Err(error) => {
                        if let Err(fault) = self.remove_handle(server_handle) {
                            server_initial.abandon();
                            client_initial.abandon();
                            return Err(fault);
                        }
                        Err(ServiceFault::Host(error.result_code()))
                    }
                }
            }
            Err(error) => Err(ServiceFault::Host(error.result_code())),
        };
        if let Err(fault) = self.retirement(server_initial.into_owned()) {
            client_initial.abandon();
            return Err(fault);
        }
        self.retirement(client_initial.into_owned())?;
        result
    }
    fn export(&self, service: ServiceSession, kind: SessionExport) -> Result<u32, ServiceFault> {
        let created = self.create_session();
        let (server_handle, client_handle, endpoint) = match created {
            Ok((server, client, endpoint)) => (server, client, Some(endpoint)),
            Err(ServiceFault::Host(_)) if self.profile() == ServiceProfile::Hle => (0, 0, None),
            Err(ServiceFault::Host(code)) if code == KernelError::OutOfResource.result_code() => {
                return Err(ServiceFault::Host(
                    jinnxd_ipc::result::hipc::OUT_OF_SESSIONS,
                ));
            }
            Err(fault) => return Err(fault),
        };
        // HLE ignores CreateSession's result. Cloning a session assigns and can
        // replace key zero; creating a new object adds and faults if that key
        // already exists.
        self.publish(server_handle, endpoint, service, kind)
            .map_err(ServiceFault::Host)?;
        if self.profile() == ServiceProfile::Hle && kind == SessionExport::Object {
            self.wake.signal();
        }
        Ok(client_handle)
    }
    pub fn shutdown(&self) -> Result<(), HostedShutdownError> {
        self.shutdown_with(|name, unregister| match unregister(name) {
            Ok(_) | Err(SmClientError::Result(_)) => Ok(()),
            Err(error) => Err(HostedShutdownError::Sm(error)),
        })
    }
    pub fn shutdown_hle(&self) -> Result<(), ServiceFault> {
        if self.profile() != ServiceProfile::Hle {
            return Err(kernel_fault(KernelError::InvalidState));
        }
        self.shutdown_with(|_, _| Err(kernel_fault(KernelError::InvalidState)))
    }
    /// Closes everything the server owns and returns the first failure, which
    /// ends none of the steps after it: what they release would otherwise
    /// stay with the server. Only a fault while a port unregisters does.
    fn shutdown_with<E: From<ServiceFault>>(
        &self,
        unregister_port: impl Fn(jinnxd_ipc::sm::ServiceName, &ServiceUnregister) -> Result<(), E>,
    ) -> Result<(), E> {
        if self.profile() == ServiceProfile::Hle
            && self.hle_shutdown_started.swap(true, Ordering::AcqRel)
        {
            return Ok(());
        }
        let mut failure = None;
        let mut keep_first = |result: Result<(), ServiceFault>| {
            if let Err(fault) = result {
                failure.get_or_insert(E::from(fault));
            }
        };
        let _worker = self.worker.lock().unwrap();
        let wake_handle = *self.wake_handle.lock().unwrap();
        if let Some(handle) = wake_handle {
            keep_first(self.remove_handle(handle));
        }
        for handle in self.session_handles() {
            if self.profile() == ServiceProfile::Horizon {
                keep_first(self.close_session(handle));
            } else {
                let session = self.state.lock().unwrap().sessions.get(&handle).cloned();
                let Some(session) = session else { continue };
                let mut service = session.borrow_service();
                keep_first(service.close());
                keep_first(service.destroy_at_exit());
            }
        }
        let sessions = {
            let mut state = self.state.lock().unwrap();
            state.session_order.clear();
            state.hle_session_positions.clear();
            state.hle_free_session_positions.clear();
            std::mem::take(&mut state.sessions)
        };
        drop(sessions);
        // Closing a session unregisters its events; any left are closed here.
        let events = std::mem::take(&mut self.state.lock().unwrap().events);
        for handle in events.into_keys() {
            keep_first(self.remove_handle(handle));
        }
        let ports = self.state.lock().unwrap().port_order.clone();
        for handle in ports {
            let managed = {
                let mut state = self.state.lock().unwrap();
                state.wait_order.retain(|entry| *entry != handle);
                state
                    .ports
                    .get(&handle)
                    .and_then(|port| port.managed.clone())
            };
            if let Some((name, unregister)) = managed {
                // Server teardown ignores an SM result failure, but a fault
                // leaves this and every later port open and registered. They
                // go with the server's last owner.
                if let Err(fault) = unregister_port(name, &unregister) {
                    return Err(failure.unwrap_or(fault));
                }
                keep_first(self.remove_handle(handle));
            }
            let detached = {
                let mut state = self.state.lock().unwrap();
                state.port_order.retain(|entry| *entry != handle);
                state.ports.remove(&handle)
            };
            drop(detached);
        }
        failure.map_or(Ok(()), Err)
    }
}
fn kernel_fault(error: KernelError) -> ServiceFault {
    ServiceFault::Host(error.result_code())
}
struct SessionHost<'a>(&'a HostedServer);
impl ServiceHost for SessionHost<'_> {
    fn native_host(&self) -> Option<&dyn std::any::Any> {
        Some(self.0)
    }
    fn read(&mut self, address: u64, output: &mut [u8]) -> Result<(), u32> {
        self.0
            .thread
            .process
            .memory
            .ipc_read(address, output)
            .map_err(KernelError::result_code)
    }
    fn write(&mut self, address: u64, input: &[u8]) -> Result<(), u32> {
        self.0
            .thread
            .process
            .memory
            .ipc_write(address, input)
            .map_err(KernelError::result_code)
    }
    fn export_session(
        &mut self,
        session: ServiceSession,
        kind: SessionExport,
    ) -> Result<u32, ServiceFault> {
        self.0.export(session, kind)
    }
}
