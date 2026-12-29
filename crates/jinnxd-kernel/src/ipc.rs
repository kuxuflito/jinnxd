//! Kernel session endpoints and guest HIPC transport.

use crate::KernelError;
use crate::references::{RetirementContext, RetirementResult};
mod operation;
#[cfg(test)]
mod retirement_tests;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod transport_tests;
use jinnxd_ipc::{Message, PointerDescriptor, ReceiveMode};
pub use operation::{IpcFailure, IpcFaultBacking};

/// A fault that ends the process, distinct from a guest kernel result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IpcFault {
    CommandBufferRead { address: u64 },
    CommandBufferWrite { address: u64 },
    MemoryCopy { address: u64, write: bool },
    ReferenceIncrementOverflow,
    ReferenceDecrementUnderflow { address: u64, count: i32 },
    MissingMemoryBlock { address: u64 },
}
#[derive(Debug)]
pub enum IpcError {
    ResourceWait(Box<crate::ProcessError>),
    Kernel(KernelError),
    Fault(IpcFault),
    Retirement(Box<KernelRetirementFault>),
}
impl From<KernelError> for IpcError {
    fn from(error: KernelError) -> Self {
        Self::Kernel(error)
    }
}
impl From<crate::PreparationError> for IpcError {
    fn from(error: crate::PreparationError) -> Self {
        match error {
            crate::PreparationError::MissingMemoryBlock { address } => {
                Self::Fault(IpcFault::MissingMemoryBlock { address })
            }
            crate::PreparationError::IpcReferenceCount {
                address,
                count,
                restoring,
            } => Self::Fault(if restoring {
                IpcFault::ReferenceDecrementUnderflow { address, count }
            } else {
                IpcFault::ReferenceIncrementOverflow
            }),
            crate::PreparationError::ResourceWait(error) => Self::ResourceWait(error),
            crate::PreparationError::Kernel(error) => Self::Kernel(error),
            crate::PreparationError::Allocation(_) => Self::Kernel(KernelError::OutOfMemory),
            _ => Self::Kernel(KernelError::InvalidMemoryState),
        }
    }
}
pub const TLS_COMMAND_BUFFER_SIZE: u64 = 0x100;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandBuffer {
    pub address: u64,
    pub size: u64,
    pub custom: bool,
}
impl CommandBuffer {
    pub fn tls(address: u64) -> Self {
        Self {
            address,
            size: TLS_COMMAND_BUFFER_SIZE,
            custom: false,
        }
    }
    pub fn user(address: u64, size: u64) -> Result<Self, KernelError> {
        if address & 0xfff != 0 {
            return Err(KernelError::InvalidAddress);
        }
        if size == 0 || size & 0xfff != 0 {
            return Err(KernelError::InvalidSize);
        }
        if address.checked_add(size).is_none() {
            return Err(KernelError::InvalidMemoryState);
        }
        Ok(Self {
            address,
            size,
            custom: true,
        })
    }
}

struct ReceiveList {
    mode: ReceiveMode,
    entries: Vec<jinnxd_ipc::ReceiveEntry>,
    buffer: CommandBuffer,
    offset: u32,
}
impl ReceiveList {
    fn read(
        context: &IpcProcessContext,
        header: [u32; 2],
        message_size: usize,
        buffer: CommandBuffer,
    ) -> Result<Self, IpcError> {
        // Reading the receive list takes the server's declared entries without applying
        // the client's command-buffer offset checks, including an empty list.
        let mode = match (header[1] >> 10) & 15 {
            0 => ReceiveMode::None,
            1 => ReceiveMode::Inline,
            2 => ReceiveMode::Auto,
            mode => ReceiveMode::Explicit((mode - 2) as u8),
        };
        let count = match mode {
            ReceiveMode::None | ReceiveMode::Inline => 0,
            ReceiveMode::Auto => 1,
            ReceiveMode::Explicit(count) => usize::from(count),
        };
        let header_offset = ((header[1] >> 20) & 0x7ff) as u64 * 4;
        let offset = if header_offset == 0 {
            message_size as u64
        } else {
            header_offset
        };
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(count)
            .map_err(|_| KernelError::OutOfMemory)?;
        for index in 0..count {
            let bytes = live_slot::<8>(context, buffer, offset as usize + index * 8)?;
            let packed = u64::from_le_bytes(bytes);
            entries.push(jinnxd_ipc::ReceiveEntry {
                address: packed & 0xffffffffffff,
                size: (packed >> 48) as u16,
            });
        }
        Ok(Self {
            mode,
            entries,
            buffer,
            offset: 0,
        })
    }
    fn address(
        &mut self,
        descriptor: PointerDescriptor,
        message_size: usize,
    ) -> Result<u64, KernelError> {
        let fail = KernelError::OutOfResource;
        let (base, size) = match self.mode {
            ReceiveMode::None => return Err(fail),
            ReceiveMode::Inline => {
                let base = self
                    .buffer
                    .address
                    .checked_add(message_size as u64)
                    .ok_or(fail)?;
                (
                    base,
                    self.buffer
                        .size
                        .checked_sub(message_size as u64)
                        .ok_or(fail)?,
                )
            }
            ReceiveMode::Auto => {
                let entry = self.entries.first().ok_or(fail)?;
                (entry.address & 0x7fffffffff, u64::from(entry.size))
            }
            ReceiveMode::Explicit(_) => {
                let entry = self
                    .entries
                    .get(usize::from(descriptor.receive_index()))
                    .ok_or(fail)?;
                let address = entry.address & 0x7fffffffff;
                if address == 0 || entry.size == 0 || entry.size < descriptor.size {
                    return Err(fail);
                }
                return Ok(address);
            }
        };
        if size == 0 {
            return Err(fail);
        }
        let address = base
            .checked_add(u64::from(self.offset))
            .and_then(|v| v.checked_add(15))
            .map(|v| v & !15)
            .ok_or(fail)?;
        let end = address
            .checked_add(u64::from(descriptor.size))
            .filter(|v| *v > address)
            .ok_or(fail)?;
        // The cursor is recorded as a 32-bit wrapping difference.
        self.offset = (end as u32).wrapping_sub(base as u32);
        if end > base.checked_add(size).ok_or(fail)? {
            return Err(fail);
        }
        Ok(address)
    }
}

fn pack_pointer(descriptor: PointerDescriptor, address: u64) -> [u8; 8] {
    let word = (address << 32)
        | ((address >> 20) & 0xf000)
        | ((address >> 30) & 0xffc0)
        | (u64::from(descriptor.words[0]) & 0xffff000f);
    word.to_le_bytes()
}

pub use crate::ipc_memory::BorrowedCommandBuffer;
use crate::ipc_memory::MappedBuffer;
use crate::{
    CountedObject, KernelReferences, KernelRetirementFault, KernelRetirementOwner, OwnedObject,
    Resource, ResourceLimit, ResourceReservation, RetainedObject, RetainedProcessMemory,
    SyncObject,
};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, MutexGuard, Weak},
};

/// Retains process memory without retaining its handle table's endpoints.
pub struct IpcProcessContext {
    pub process_id: u64,
    pub memory: RetainedProcessMemory,
    pub process_object: RetainedObject,
    handles: Weak<crate::HandleTableLock>,
}
impl IpcProcessContext {
    pub(crate) fn new(
        process_id: u64,
        memory: RetainedProcessMemory,
        process_object: RetainedObject,
        handles: &Arc<crate::HandleTableLock>,
    ) -> Arc<Self> {
        Arc::new(Self {
            process_id,
            memory,
            process_object,
            handles: Arc::downgrade(handles),
        })
    }
    fn table(&self) -> Result<Arc<crate::HandleTableLock>, KernelError> {
        self.handles.upgrade().ok_or(KernelError::InvalidHandle)
    }
}
#[derive(Clone)]
pub struct IpcThreadContext {
    pub process: Arc<IpcProcessContext>,
    pub thread_id: u64,
    pub thread_object: RetainedObject,
    pub tls_address: u64,
    pub termination_requested: Arc<std::sync::atomic::AtomicBool>,
}

struct Request {
    client: IpcThreadContext,
    buffer: CommandBuffer,
    borrowed: Option<BorrowedCommandBuffer>,
    mappings: Vec<MappedBuffer>,
    completion: Option<crate::WritableEvent>,
    wake: crate::SchedulerWake,
    result: Option<Result<(), KernelError>>,
}
impl Request {
    fn finish(&mut self, result: Result<(), KernelError>) -> Result<(), IpcError> {
        if self.result.is_some() {
            return Ok(());
        }
        MappedBuffer::cleanup_all(&mut self.mappings)?;
        self.prepare_completion(result)
    }
    fn prepare_completion(&mut self, result: Result<(), KernelError>) -> Result<(), IpcError> {
        if self.completion.is_some()
            && let Err(error) = result
        {
            let mut bytes = [0; 12];
            bytes[8..].copy_from_slice(&error.result_code().to_le_bytes());
            let _ = self
                .client
                .process
                .memory
                .ipc_write(self.buffer.address, &bytes);
        }
        if let Some(borrowed) = self.borrowed.take() {
            match borrowed.finish_raw().map_err(IpcError::from) {
                Err(IpcError::Kernel(_)) | Ok(()) => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
}
impl Drop for Request {
    fn drop(&mut self) {
        for mapping in self.mappings.drain(..) {
            mapping.abandon();
        }
        if let Some(borrowed) = self.borrowed.take() {
            borrowed.abandon();
        }
    }
}
fn finish_request(
    request: &Arc<Mutex<Request>>,
    result: Result<(), KernelError>,
) -> Result<(), IpcError> {
    let wake = {
        let mut request = request.lock().expect("IPC request lock");
        if request.result.is_some() {
            return Ok(());
        }
        request.finish(result)?;
        request.wake.clone()
    };
    wake.with_scheduler(|scheduler| complete_request(scheduler, request, result));
    Ok(())
}
fn complete_request(
    scheduler: &mut crate::Scheduler,
    request: &Arc<Mutex<Request>>,
    result: Result<(), KernelError>,
) {
    let (event, client) = {
        let mut request = request.lock().expect("IPC request lock");
        if request.result.is_some() {
            return;
        }
        request.result = Some(result);
        (
            request.completion.clone(),
            crate::ThreadId(request.client.thread_id),
        )
    };
    if let Some(event) = event {
        event.signal_in(scheduler);
    } else if scheduler
        .thread(client)
        .is_ok_and(|thread| thread.status == crate::ThreadStatus::Waiting)
    {
        scheduler.apply_foreign(client, |scheduler| {
            scheduler.complete_wait(client, result, -1).map(|_| ())
        });
    }
}
struct SessionState {
    closed: bool,
    requests: VecDeque<Arc<Mutex<Request>>>,
    active: Option<Arc<Mutex<Request>>>,
}
/// The parent session's real creator owner and existing resource charge.
/// Host disposal of a session whose kernel references were never released
/// abandons its numerical charge.
pub struct SessionResource {
    pending_creator: Option<Arc<crate::ProcessIdentity>>,
    creator: Option<OwnedObject>,
    reservation: Option<ResourceReservation>,
    raw_limit: Option<Arc<ResourceLimit>>,
    retirement_owner: Arc<KernelRetirementOwner>,
}
impl SessionResource {
    pub fn reserved(
        creator: Arc<crate::ProcessIdentity>,
        reservation: ResourceReservation,
        retirement_owner: Arc<KernelRetirementOwner>,
    ) -> Self {
        Self {
            pending_creator: Some(creator),
            creator: None,
            reservation: Some(reservation),
            raw_limit: None,
            retirement_owner,
        }
    }
    pub fn raw(
        creator: Arc<crate::ProcessIdentity>,
        limit: Arc<ResourceLimit>,
        retirement_owner: Arc<KernelRetirementOwner>,
    ) -> Self {
        Self {
            pending_creator: Some(creator),
            creator: None,
            reservation: None,
            raw_limit: Some(limit),
            retirement_owner,
        }
    }
    fn activate(&mut self) {
        self.creator = self.pending_creator.take().map(OwnedObject::retain);
    }
    pub fn retire(mut self, context: &RetirementContext) -> RetirementResult {
        if let Some(reservation) = self.reservation.take() {
            reservation.release();
        }
        if let Some(limit) = self.raw_limit.take() {
            limit.release_unreserved(Resource::Session, 1);
        }
        if let Some(creator) = self.creator.take() {
            return creator.release(context);
        }
        Ok(())
    }
    pub fn abandon(mut self) {
        if let Some(reservation) = self.reservation.take() {
            reservation.abandon();
        }
        self.raw_limit.take();
        if let Some(creator) = self.creator.take() {
            creator.abandon();
        }
    }
}
struct SessionLifetime {
    resource: Option<SessionResource>,
    port: Option<Arc<PortCapacity>>,
}
struct SessionShared {
    parent_references: std::sync::atomic::AtomicI32,
    state: Mutex<SessionState>,
    synchronization: crate::synchronization::SourceState,
    lifetime: Mutex<SessionLifetime>,
    retirement_owner: Arc<KernelRetirementOwner>,
}
impl crate::synchronization::WaitSource for SessionShared {
    fn source(&self) -> &crate::synchronization::SourceState {
        &self.synchronization
    }
    fn readiness(&self, _scheduler: &crate::Scheduler) -> bool {
        let state = self.state.lock().expect("IPC session lock");
        state.closed || (state.active.is_none() && !state.requests.is_empty())
    }
}
impl SessionShared {
    fn wake(&self) -> &crate::SchedulerWake {
        self.synchronization.wake()
    }
    fn retire(&self, client: bool, context: &RetirementContext) -> RetirementResult {
        self.close(client).map_err(KernelRetirementFault::Ipc)?;
        // Raw reacquisition can retire the same endpoint more than once.
        let count = self
            .parent_references
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
            .wrapping_sub(1);
        let (resource, port) = {
            let mut lifetime = self.lifetime.lock().expect("IPC lifetime lock");
            if count == 0 {
                (lifetime.resource.take(), lifetime.port.take())
            } else {
                (None, None)
            }
        };
        if let Some(port) = port {
            self.wake().with_scheduler(|scheduler| {
                let count = port
                    .count
                    .fetch_sub(1, std::sync::atomic::Ordering::SeqCst)
                    .wrapping_sub(1);
                if count == port.max_sessions {
                    scheduler.signal_object(port.as_ref());
                }
            });
        }
        if let Some(resource) = resource {
            return resource.retire(context);
        }
        Ok(())
    }
    fn close(&self, client_disconnected: bool) -> Result<(), IpcError> {
        let already_closed = self.wake().with_scheduler(|_| {
            let mut state = self.state.lock().expect("IPC session lock");
            if client_disconnected && state.closed {
                return true;
            }
            state.closed = true;
            false
        });
        if already_closed {
            return Ok(());
        }
        loop {
            let request = self.wake().with_scheduler(|_| {
                let mut state = self.state.lock().expect("IPC session lock");
                state.active.take().or_else(|| state.requests.pop_front())
            });
            let Some(request) = request else {
                break;
            };
            if client_disconnected {
                let complete = {
                    let mut request = request.lock().expect("IPC request lock");
                    for mapping in request.mappings.drain(..) {
                        mapping.abandon();
                    }
                    if request
                        .client
                        .termination_requested
                        .load(std::sync::atomic::Ordering::Acquire)
                    {
                        if let Some(borrowed) = request.borrowed.take() {
                            borrowed.abandon();
                        }
                        false
                    } else if request.completion.is_some() {
                        request.prepare_completion(Err(KernelError::PortRemoteClosed))?;
                        true
                    } else {
                        false
                    }
                };
                if complete {
                    self.wake().with_scheduler(|scheduler| {
                        complete_request(scheduler, &request, Err(KernelError::PortRemoteClosed))
                    });
                }
            } else {
                finish_request(&request, Err(KernelError::PortRemoteClosed))?;
            }
        }
        if client_disconnected {
            self.wake().with_scheduler(|scheduler| {
                scheduler.signal_object_result(self, Err(KernelError::PortRemoteClosed))
            });
        }
        Ok(())
    }
}

impl Drop for SessionShared {
    fn drop(&mut self) {
        if let Some(resource) = self
            .lifetime
            .get_mut()
            .expect("IPC lifetime lock")
            .resource
            .take()
        {
            resource.abandon();
        }
    }
}

pub struct ClientSession {
    shared: Arc<SessionShared>,
    references: KernelReferences,
    synchronization: crate::synchronization::SourceState,
    pending_server: Mutex<Option<Arc<ServerSession>>>,
}
pub struct ServerSession {
    shared: Arc<SessionShared>,
    references: KernelReferences,
    pending_client: Weak<ClientSession>,
}
impl crate::synchronization::WaitSource for ClientSession {
    fn source(&self) -> &crate::synchronization::SourceState {
        &self.synchronization
    }
    fn readiness(&self, _scheduler: &crate::Scheduler) -> bool {
        false
    }
}
impl CountedObject for ClientSession {
    fn references(&self) -> &KernelReferences {
        &self.references
    }
    fn retire(&self, context: &RetirementContext) -> RetirementResult {
        self.close(context)
    }
    fn retain_retirement_backing(&self, object: Arc<dyn CountedObject>) {
        self.shared.retirement_owner.retain_backing(object);
    }
}
impl CountedObject for ServerSession {
    fn references(&self) -> &KernelReferences {
        &self.references
    }
    fn retire(&self, context: &RetirementContext) -> RetirementResult {
        self.close(context)
    }
    fn retain_retirement_backing(&self, object: Arc<dyn CountedObject>) {
        self.shared.retirement_owner.retain_backing(object);
    }
}

/// Kernel handle ownership supplies the last-reference close behavior.
pub fn session_pair(
    wake: &crate::SchedulerWake,
    resource: Option<SessionResource>,
) -> (Arc<ServerSession>, Arc<ClientSession>) {
    pair(wake, resource, None)
}
fn pair(
    wake: &crate::SchedulerWake,
    mut resource: Option<SessionResource>,
    port: Option<Arc<PortCapacity>>,
) -> (Arc<ServerSession>, Arc<ClientSession>) {
    if let Some(resource) = resource.as_mut() {
        resource.activate();
    }
    let retirement_owner = resource
        .as_ref()
        .map_or_else(KernelRetirementOwner::new, |resource| {
            resource.retirement_owner.clone()
        });
    let shared = Arc::new(SessionShared {
        synchronization: crate::synchronization::SourceState::new(wake),
        parent_references: std::sync::atomic::AtomicI32::new(2),
        retirement_owner,
        state: Mutex::new(SessionState {
            closed: false,
            requests: VecDeque::new(),
            active: None,
        }),
        lifetime: Mutex::new(SessionLifetime { resource, port }),
    });
    let client = Arc::new(ClientSession {
        references: KernelReferences::new(),
        shared: shared.clone(),
        synchronization: crate::synchronization::SourceState::new(wake),
        pending_server: Mutex::new(None),
    });
    let server = Arc::new(ServerSession {
        references: KernelReferences::new(),
        shared,
        pending_client: Arc::downgrade(&client),
    });
    (server, client)
}

/// Tickets retain request backing; completion resumes the actual client thread.
/// Client termination does not remove server requests or mappings.
#[derive(Clone)]
pub(crate) struct RequestTicket {
    request: Arc<Mutex<Request>>,
}
/// An unpublished synchronous request keeps closure validation and publication
/// in one endpoint transaction. The caller acquires its scheduler guard first.
pub(crate) struct SyncAdmission<'a> {
    shared: &'a Arc<SessionShared>,
    state: Option<MutexGuard<'a, SessionState>>,
    request: Option<Arc<Mutex<Request>>>,
}
/// Async validation leaves the caller's borrowed command memory untouched on failure.
pub(crate) struct AsyncAdmission<'a> {
    admission: SyncAdmission<'a>,
}
impl AsyncAdmission<'_> {
    pub(crate) fn publish(
        self,
        borrowed: BorrowedCommandBuffer,
        scheduler: &mut crate::Scheduler,
    ) -> RequestTicket {
        {
            let mut request = self
                .admission
                .request
                .as_ref()
                .expect("unpublished request")
                .lock()
                .expect("IPC request lock");
            assert!(borrowed.matches(&request.client.process.memory, request.buffer));
            request.borrowed = Some(borrowed);
        }
        self.admission.publish(scheduler)
    }
}
/// Retains unpublished resources until the caller releases its scheduler guard.
pub(crate) struct UnpublishedRequest {
    _request: Arc<Mutex<Request>>,
}
impl SyncAdmission<'_> {
    /// Call only after scheduler admission succeeds. The endpoint guard is
    /// released before publishing the server readiness notification.
    pub(crate) fn publish(mut self, scheduler: &mut crate::Scheduler) -> RequestTicket {
        let request = self.request.take().expect("unpublished request");
        let state = self.state.as_mut().expect("IPC admission guard");
        state.requests.push_back(request.clone());
        let first = state.requests.len() == 1;
        self.state.take();
        if first {
            scheduler.signal_object(self.shared.as_ref());
        }
        RequestTicket { request }
    }
    pub(crate) fn discard(mut self) -> UnpublishedRequest {
        self.state.take();
        UnpublishedRequest {
            _request: self.request.take().expect("unpublished request"),
        }
    }
}
impl Drop for SyncAdmission<'_> {
    fn drop(&mut self) {
        // Actual syscall callers use discard on pause faults and drop its
        // retained bundle only after releasing their scheduler guard.
        self.state.take();
    }
}
impl RequestTicket {
    pub(crate) fn result(&self) -> Option<Result<(), KernelError>> {
        self.request.lock().expect("IPC request lock").result
    }
}
impl ClientSession {
    /// Called when the last kernel reference to the endpoint retires. Raw lookup
    /// and pending request Arcs retain backing without keeping the channel open.
    pub fn close(&self, context: &RetirementContext) -> RetirementResult {
        self.shared.retire(true, context)
    }
    /// A guest may wait on the client endpoint, but nothing signals it.
    pub fn readiness(self: &Arc<Self>) -> Arc<SyncObject> {
        self.clone()
    }
    /// The syscall retains its context and client endpoint outside the scheduler
    /// guard. Validation errors therefore destroy no retained request owners.
    pub(crate) fn begin_sync<'a>(
        &'a self,
        client: &IpcThreadContext,
        buffer: CommandBuffer,
        terminating: bool,
    ) -> Result<SyncAdmission<'a>, KernelError> {
        let mut state = self.shared.state.lock().expect("IPC session lock");
        if state.closed {
            return Err(KernelError::PortRemoteClosed);
        }
        if terminating
            || client
                .termination_requested
                .load(std::sync::atomic::Ordering::Acquire)
        {
            return Err(KernelError::ThreadTerminating);
        }
        state
            .requests
            .try_reserve(1)
            .map_err(|_| KernelError::OutOfMemory)?;
        let request = Arc::new(Mutex::new(Request {
            client: client.clone(),
            buffer,
            borrowed: None,
            mappings: Vec::new(),
            completion: None,
            wake: self.shared.wake().clone(),
            result: None,
        }));
        Ok(SyncAdmission {
            shared: &self.shared,
            state: Some(state),
            request: Some(request),
        })
    }
    pub(crate) fn begin_async<'a>(
        &'a self,
        client: &IpcThreadContext,
        buffer: CommandBuffer,
        completion: crate::WritableEvent,
    ) -> Result<AsyncAdmission<'a>, KernelError> {
        let mut state = self.shared.state.lock().expect("IPC session lock");
        if state.closed {
            return Err(KernelError::PortRemoteClosed);
        }
        state
            .requests
            .try_reserve(1)
            .map_err(|_| KernelError::OutOfMemory)?;
        let request = Arc::new(Mutex::new(Request {
            client: client.clone(),
            buffer,
            borrowed: None,
            mappings: Vec::new(),
            completion: Some(completion),
            wake: self.shared.wake().clone(),
            result: None,
        }));
        Ok(AsyncAdmission {
            admission: SyncAdmission {
                shared: &self.shared,
                state: Some(state),
                request: Some(request),
            },
        })
    }
}
impl ServerSession {
    pub fn close(&self, context: &RetirementContext) -> RetirementResult {
        self.shared.retire(false, context)
    }
    pub fn readiness(&self) -> Arc<SyncObject> {
        self.shared.clone()
    }
    pub fn receive(
        &self,
        server: &IpcThreadContext,
        buffer: CommandBuffer,
    ) -> Result<(), IpcFailure> {
        let request = self.shared.wake().with_scheduler(|_| {
            let mut state = self.shared.state.lock().expect("IPC session lock");
            if state.closed {
                return Err(IpcFailure::kernel(KernelError::PortRemoteClosed));
            }
            if state.active.is_some() {
                return Err(IpcFailure::kernel(KernelError::NotFound));
            }
            let request = state
                .requests
                .pop_front()
                .ok_or_else(|| IpcFailure::kernel(KernelError::NotFound))?;
            state.active = Some(request.clone());
            Ok(request)
        })?;
        operation::receive(self.shared.clone(), request, server.clone(), buffer)
    }
    pub fn reply(
        &self,
        server: &IpcThreadContext,
        buffer: CommandBuffer,
    ) -> Result<(), IpcFailure> {
        let request = self.shared.wake().with_scheduler(|scheduler| {
            let mut state = self.shared.state.lock().expect("IPC session lock");
            let request = state
                .active
                .take()
                .ok_or_else(|| IpcFailure::kernel(KernelError::InvalidState))?;
            let pending = !state.requests.is_empty();
            drop(state);
            if pending {
                scheduler.signal_object(self.shared.as_ref());
            }
            Ok(request)
        })?;
        operation::reply(self.shared.clone(), request, server.clone(), buffer)
    }
}

struct PortCapacity {
    count: std::sync::atomic::AtomicI32,
    max_sessions: i32,
    synchronization: crate::synchronization::SourceState,
}
impl crate::synchronization::WaitSource for PortCapacity {
    fn source(&self) -> &crate::synchronization::SourceState {
        &self.synchronization
    }
    fn readiness(&self, _scheduler: &crate::Scheduler) -> bool {
        false
    }
}
impl PortCapacity {
    fn increment(&self) -> bool {
        use std::sync::atomic::Ordering;
        loop {
            let current = self.count.load(Ordering::Relaxed);
            if current >= self.max_sessions {
                return false;
            }
            if self
                .count
                .compare_exchange(
                    current,
                    current.wrapping_add(1),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_ok()
            {
                return true;
            }
        }
    }
}
pub struct LightClientSession;
pub struct LightServerSession;
/// Light sessions get handles, but their request protocol is not implemented.
pub fn light_session_pair() -> (Arc<LightServerSession>, Arc<LightClientSession>) {
    (Arc::new(LightServerSession), Arc::new(LightClientSession))
}
struct PortState {
    incoming: VecDeque<OwnedObject>,
    light_incoming: VecDeque<Arc<LightServerSession>>,
}
struct PortShared {
    state: Mutex<PortState>,
    capacity: Arc<PortCapacity>,
    light: bool,
    synchronization: crate::synchronization::SourceState,
}
impl PortShared {
    fn wake(&self) -> &crate::SchedulerWake {
        self.synchronization.wake()
    }
}
impl crate::synchronization::WaitSource for PortShared {
    fn source(&self) -> &crate::synchronization::SourceState {
        &self.synchronization
    }
    fn readiness(&self, _scheduler: &crate::Scheduler) -> bool {
        let state = self.state.lock().expect("IPC port lock");
        if self.light {
            !state.light_incoming.is_empty()
        } else {
            !state.incoming.is_empty()
        }
    }
}
impl Drop for PortShared {
    fn drop(&mut self) {
        // KServerPort has no destructor that decrements unaccepted sessions.
        for incoming in self
            .state
            .get_mut()
            .expect("IPC port lock")
            .incoming
            .drain(..)
        {
            incoming.abandon();
        }
    }
}
pub struct ClientPort {
    shared: Arc<PortShared>,
}
pub struct ServerPort {
    shared: Arc<PortShared>,
}
pub fn port_pair(
    wake: &crate::SchedulerWake,
    max_sessions: u32,
    light: bool,
) -> Result<(Arc<ServerPort>, Arc<ClientPort>), KernelError> {
    if max_sessions == 0 {
        return Err(KernelError::InvalidSize);
    }
    Ok(service_port_pair(wake, max_sessions as i32, light))
}
/// The active SM registration caller constructs ports with an unchecked signed
/// limit. Registration succeeds for nonpositive limits; connecting cannot.
pub fn service_port_pair(
    wake: &crate::SchedulerWake,
    max_sessions: i32,
    light: bool,
) -> (Arc<ServerPort>, Arc<ClientPort>) {
    let shared = Arc::new(PortShared {
        synchronization: crate::synchronization::SourceState::new(wake),
        state: Mutex::new(PortState {
            incoming: VecDeque::new(),
            light_incoming: VecDeque::new(),
        }),
        capacity: Arc::new(PortCapacity {
            count: std::sync::atomic::AtomicI32::new(0),
            max_sessions,
            synchronization: crate::synchronization::SourceState::new(wake),
        }),
        light,
    });
    (
        Arc::new(ServerPort {
            shared: shared.clone(),
        }),
        Arc::new(ClientPort { shared }),
    )
}

impl ClientPort {
    /// A guest may wait on the client port, but nothing signals it.
    pub fn readiness(&self) -> Arc<SyncObject> {
        self.shared.capacity.clone()
    }
    pub fn is_light(&self) -> bool {
        self.shared.light
    }
    pub fn session_count(&self) -> u32 {
        self.shared
            .capacity
            .count
            .load(std::sync::atomic::Ordering::Relaxed) as u32
    }
    pub fn connect_light(&self) -> Result<Arc<LightClientSession>, KernelError> {
        if !self.shared.light {
            return Err(KernelError::InvalidHandle);
        }
        if !self.shared.capacity.increment() {
            return Err(KernelError::SessionCountExceeded);
        }
        let (server, client) = light_session_pair();
        let result = self.shared.wake().with_scheduler(|scheduler| {
            let mut state = self.shared.state.lock().expect("IPC port lock");
            state
                .light_incoming
                .try_reserve(1)
                .map_err(|_| KernelError::OutOfMemory)?;
            state.light_incoming.push_back(server);
            let first = state.light_incoming.len() == 1;
            drop(state);
            if first {
                scheduler.signal_object(self.shared.as_ref());
            }
            Ok(())
        });
        if let Err(error) = result {
            self.shared
                .capacity
                .count
                .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            return Err(error);
        }
        // A light session never returns its port capacity.
        Ok(client)
    }
    pub fn connect(
        &self,
        resource: Option<SessionResource>,
    ) -> Result<Arc<ClientSession>, IpcError> {
        if self.shared.light {
            return Err(KernelError::InvalidHandle.into());
        }
        if !self.shared.capacity.increment() {
            return Err(KernelError::SessionCountExceeded.into());
        }
        let (server, client) = pair(
            self.shared.wake(),
            resource,
            Some(self.shared.capacity.clone()),
        );
        *client
            .pending_server
            .lock()
            .expect("pending IPC endpoint lock") = Some(server.clone());
        let mut server_owner = Some(OwnedObject::initial(server));
        let enqueue: Result<(), KernelError> = self.shared.wake().with_scheduler(|scheduler| {
            let mut state = self.shared.state.lock().expect("IPC port lock");
            state
                .incoming
                .try_reserve(1)
                .map_err(|_| KernelError::OutOfMemory)?;
            state
                .incoming
                .push_back(server_owner.take().expect("unpublished server endpoint"));
            let first = state.incoming.len() == 1;
            drop(state);
            if first {
                scheduler.signal_object(self.shared.as_ref());
            }
            Ok(())
        });
        if let Err(error) = enqueue {
            let context = crate::runtime::current::current()
                .map_or_else(RetirementContext::native, |caller| {
                    caller.process.owner_retirement_context()
                });
            OwnedObject::initial(client)
                .release(&context)
                .map_err(|fault| IpcError::Retirement(Box::new(fault)))?;
            server_owner
                .take()
                .expect("unpublished server endpoint")
                .release(&context)
                .map_err(|fault| IpcError::Retirement(Box::new(fault)))?;
            return Err(error.into());
        }
        Ok(client)
    }
}
impl ServerPort {
    pub fn is_light(&self) -> bool {
        self.shared.light
    }
    pub fn readiness(&self) -> Arc<SyncObject> {
        self.shared.clone()
    }
    /// Registered SM lookup enqueues an ordinary session directly, even on a
    /// light port or a port whose client capacity is already exhausted.
    pub fn enqueue(&self, session: Arc<ServerSession>) -> Result<(), KernelError> {
        self.shared
            .wake()
            .with_scheduler(|scheduler| self.enqueue_in(scheduler, session))
    }
    fn enqueue_in(
        &self,
        scheduler: &mut crate::Scheduler,
        session: Arc<ServerSession>,
    ) -> Result<(), KernelError> {
        let mut state = self.shared.state.lock().expect("IPC port lock");
        state
            .incoming
            .try_reserve(1)
            .map_err(|_| KernelError::OutOfMemory)?;
        if let Some(client) = session.pending_client.upgrade() {
            *client
                .pending_server
                .lock()
                .expect("pending IPC endpoint lock") = Some(session.clone());
        }
        state.incoming.push_back(OwnedObject::initial(session));
        let first = state.incoming.len() == 1;
        drop(state);
        if first {
            scheduler.signal_object(self.shared.as_ref());
        }
        Ok(())
    }
    pub fn accept_light(&self) -> Result<Arc<LightServerSession>, KernelError> {
        self.shared
            .wake()
            .with_scheduler(|scheduler| self.accept_light_in(scheduler))
    }
    fn accept_light_in(
        &self,
        _scheduler: &mut crate::Scheduler,
    ) -> Result<Arc<LightServerSession>, KernelError> {
        if !self.shared.light {
            return Err(KernelError::InvalidHandle);
        }
        let mut state = self.shared.state.lock().expect("IPC port lock");
        let session = state
            .light_incoming
            .pop_front()
            .ok_or(KernelError::NotFound)?;
        drop(state);
        Ok(session)
    }
    pub fn accept(&self) -> Result<OwnedObject, KernelError> {
        self.shared
            .wake()
            .with_scheduler(|scheduler| self.accept_in(scheduler))
    }
    fn accept_in(&self, _scheduler: &mut crate::Scheduler) -> Result<OwnedObject, KernelError> {
        if self.shared.light {
            return Err(KernelError::InvalidHandle);
        }
        let mut state = self.shared.state.lock().expect("IPC port lock");
        let session = state.incoming.pop_front().ok_or(KernelError::NotFound)?;
        drop(state);
        if let Some(client) = session
            .get_typed::<ServerSession>()
            .expect("ordinary IPC queue")
            .pending_client
            .upgrade()
        {
            client
                .pending_server
                .lock()
                .expect("pending IPC endpoint lock")
                .take();
        }
        Ok(session)
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("checked HIPC word"),
    )
}
fn put_word(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn message_extent(header: &[u8; 12]) -> (usize, usize) {
    let w0 = word(header, 0);
    let w1 = word(header, 4);
    let special = if w1 >> 31 != 0 { word(header, 8) } else { 0 };
    let handles = if w1 >> 31 != 0 {
        4 + (special & 1) as usize * 8
            + (((special >> 1) & 15) + ((special >> 5) & 15)) as usize * 4
    } else {
        0
    };
    let extent = 8
        + handles
        + ((w0 >> 16) & 15) as usize * 8
        + (((w0 >> 20) & 15) + ((w0 >> 24) & 15) + (w0 >> 28)) as usize * 12
        + (w1 & 0x3ff) as usize * 4;
    let receive_offset = ((w1 >> 20) & 0x7ff) as usize * 4;
    (
        extent,
        if receive_offset == 0 {
            extent
        } else {
            receive_offset
        },
    )
}
fn capture_layout(
    context: &IpcProcessContext,
    buffer: CommandBuffer,
    validate: bool,
) -> Result<Vec<u8>, IpcError> {
    let header = live_slot::<12>(context, buffer, 0)?;
    let (extent, receive_offset) = message_extent(&header);
    let mode = (word(&header, 4) >> 10) & 15;
    let count = if mode >= 3 {
        mode as usize - 2
    } else {
        usize::from(mode == 2)
    };
    let end = receive_offset + count * 8;
    if validate && (end as u64 > buffer.size || receive_offset < extent) {
        return Err(KernelError::InvalidCombination.into());
    }
    if validate && extent as u64 > buffer.size {
        return Err(KernelError::CommandBufferTooSmall.into());
    }
    let mut bytes = Vec::new();
    let length = if validate { extent.max(end) } else { extent }.max(12);
    bytes
        .try_reserve_exact(length)
        .map_err(|_| KernelError::OutOfMemory)?;
    // The wire view supplies captured counts/layout only. Descriptor slots and
    // payload bytes are read from the guest at their actual transfer phase.
    bytes.resize(length, 0);
    bytes[..12].copy_from_slice(&header);
    Ok(bytes)
}

fn copy_handle(
    source: &IpcThreadContext,
    destination: &IpcProcessContext,
    handle: u32,
) -> Result<u32, KernelError> {
    if handle == 0 {
        return Ok(0);
    }
    let object = if handle == 0xffff8001 {
        source.process.process_object.clone()
    } else if handle == 0xffff8000 {
        source.thread_object.clone()
    } else {
        source
            .process
            .table()?
            .lock()
            .expect("IPC handle lock")
            .get(handle)
            .ok_or(KernelError::InvalidHandle)?
    };
    destination
        .table()?
        .lock()
        .expect("IPC handle lock")
        .insert(object)
}
// Earlier transfers may change or unmap a later source command slot.
fn live_slot<const N: usize>(
    source: &IpcProcessContext,
    buffer: CommandBuffer,
    offset: usize,
) -> Result<[u8; N], IpcError> {
    let address = buffer.address + offset as u64;
    let mut bytes = [0; N];
    source
        .memory
        .ipc_read(address, &mut bytes)
        .map_err(|_| IpcError::Fault(IpcFault::CommandBufferRead { address }))?;
    Ok(bytes)
}
fn live_handle(
    source: &IpcThreadContext,
    buffer: CommandBuffer,
    offset: usize,
) -> Result<u32, IpcError> {
    Ok(u32::from_le_bytes(live_slot(
        &source.process,
        buffer,
        offset,
    )?))
}
fn descriptor_offset(message: &Message<'_>) -> usize {
    8 + message.special_header_word().map_or(0, |_| {
        4 + usize::from(message.pid().is_some()) * 8
            + (message.copy_handles().len() + message.move_handles().len()) * 4
    })
}
fn transfer_pointers(
    source: &IpcProcessContext,
    destination: &IpcProcessContext,
    message: &Message<'_>,
    receive: &mut ReceiveList,
    output: &mut [u8],
    buffers: (CommandBuffer, CommandBuffer),
    reply: bool,
) -> Result<bool, IpcError> {
    let (source_buffer, buffer) = buffers;
    let mut offset = descriptor_offset(message);
    let mut copied = false;
    for _ in 0..message.pointers().len() {
        let bytes = live_slot::<8>(source, source_buffer, offset)?;
        let descriptor = PointerDescriptor::from_words([word(&bytes, 0), word(&bytes, 4)]);
        let address = if descriptor.size == 0 {
            0
        } else {
            let address = receive.address(descriptor, message.message_len())?;
            if reply {
                destination.memory.ipc_copy_from(
                    &source.memory,
                    descriptor.address,
                    address,
                    u64::from(descriptor.size),
                )?;
            } else {
                source.memory.ipc_copy_to(
                    &destination.memory,
                    descriptor.address,
                    address,
                    u64::from(descriptor.size),
                )?;
            }
            copied = true;
            address
        };
        output[offset..offset + 8].copy_from_slice(&pack_pointer(descriptor, address));
        destination
            .memory
            .ipc_write(buffer.address + offset as u64, &output[offset..offset + 8])?;
        offset += 8;
    }
    Ok(copied)
}
fn transfer_raw(
    source: &IpcProcessContext,
    destination: &IpcProcessContext,
    source_buffer: CommandBuffer,
    destination_buffer: CommandBuffer,
    message: &Message<'_>,
    reply: bool,
) -> Result<bool, IpcError> {
    let size = message.raw_data().len() as u64;
    if size == 0 {
        return Ok(false);
    }
    let offset = (message.message_len() - message.raw_data().len()) as u64;
    let custom = source_buffer.custom || destination_buffer.custom;
    let client = custom.then_some((
        reply,
        if reply {
            destination_buffer.custom
        } else {
            source_buffer.custom
        },
    ));
    source.memory.ipc_copy_command(
        &destination.memory,
        source_buffer.address + offset,
        destination_buffer.address + offset,
        size,
        client,
    )?;
    Ok(custom)
}
/// Kernel named ports are shared across processes. Service-manager registrations
/// have their own protocol registry and may retain these same client endpoints.
#[derive(Default)]
pub struct NamedPorts {
    ports: Mutex<std::collections::HashMap<String, Arc<ClientPort>>>,
}
impl NamedPorts {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn register(&self, name: &str, port: Arc<ClientPort>) -> Result<(), KernelError> {
        let mut ports = self.ports.lock().expect("kernel named-port lock");
        if ports.contains_key(name) {
            return Err(KernelError::InvalidState);
        }
        ports.try_reserve(1).map_err(|_| KernelError::OutOfMemory)?;
        let mut owned = String::new();
        owned
            .try_reserve_exact(name.len())
            .map_err(|_| KernelError::OutOfMemory)?;
        owned.push_str(name);
        ports.insert(owned, port);
        Ok(())
    }
    pub fn lookup(&self, name: &str) -> Result<Arc<ClientPort>, KernelError> {
        self.ports
            .lock()
            .expect("kernel named-port lock")
            .get(name)
            .cloned()
            .ok_or(KernelError::NotFound)
    }
    pub fn remove(&self, name: &str) -> Result<(), KernelError> {
        let port = self
            .ports
            .lock()
            .expect("kernel named-port lock")
            .remove(name)
            .ok_or(KernelError::NotFound)?;
        drop(port);
        Ok(())
    }
}

#[cfg(test)]
mod signal_tests {
    use super::*;
    use crate::{Scheduler, SchedulerLock, ThreadId};
    use jinnxd_cpu::dispatch::lifecycle::ExecutionControl;

    #[test]
    fn client_disconnect_returns_the_literal_server_wait_result() {
        let kernel = SchedulerLock::new(Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        )));
        let (server, client) = session_pair(kernel.wake(), None);
        let server_owner = OwnedObject::initial(server.clone());
        let client_owner = OwnedObject::initial(client);
        let waiter = ThreadId(0x62);
        {
            let mut scheduler = kernel.lock().unwrap();
            scheduler
                .register(waiter, 0x51, 20, 0, Arc::new(ExecutionControl::default()))
                .unwrap();
            scheduler.start(waiter).unwrap();
            scheduler
                .wait_any(waiter, vec![server.readiness()], -1, &|| 0)
                .unwrap();
        }
        client_owner.release(&RetirementContext::native()).unwrap();
        assert!(server.readiness().is_signaled());
        let completion = kernel
            .lock()
            .unwrap()
            .take_completion(waiter)
            .unwrap()
            .unwrap();
        assert_eq!(completion.result, Err(KernelError::PortRemoteClosed));
        assert_eq!(completion.index, 0);
        server_owner.release(&RetirementContext::native()).unwrap();
    }
}
