use super::{
    SvcCall, SvcOutcome, SvcReply, memory, outcome::OperationError, sync::timeout_increment,
};
use crate::{
    KernelError, Process, Resource, RetainedObject, SchedulerError,
    ipc::{
        self, BorrowedCommandBuffer, ClientPort, ClientSession, CommandBuffer, IpcError,
        IpcFailure, ServerPort, ServerSession,
    },
    scheduler::{WaitCompletion, WaitStart},
    synchronization::{SyncObject, event_pair},
    thread::Thread,
};
use jinnxd_memory::GuestMemory;
use std::sync::Arc;

struct ReceiveOperation {
    handles: Vec<u32>,
    // ReplyAndReceive retains raw objects without kernel reference increments.
    _retained: Vec<RetainedObject>,
    objects: Vec<Arc<SyncObject>>,
    buffer: CommandBuffer,
    borrow: Option<BorrowedCommandBuffer>,
    timeout: i64,
}
impl Drop for ReceiveOperation {
    fn drop(&mut self) {
        // Only normal return performs unborrow; a fault skips it.
        if let Some(borrow) = &mut self.borrow {
            borrow.mark_abandoned();
        }
    }
}

struct ReceiveParameters {
    address: u64,
    count: i32,
    reply: i32,
    timeout: i64,
}

fn retirement_outcome(result: Result<SvcOutcome, OperationError>) -> SvcOutcome {
    match result {
        Ok(outcome) => outcome,
        Err(error) => SvcOutcome::from(Err(error)),
    }
}

fn finish_sync(
    result: Result<(), KernelError>,
    borrow: Option<BorrowedCommandBuffer>,
) -> Result<SvcReply, OperationError> {
    let unborrow = match borrow.map_or(Ok(()), BorrowedCommandBuffer::finish_raw) {
        Ok(()) => Ok(()),
        Err(crate::PreparationError::Kernel(error)) => Err(error),
        Err(error) => return Err(error.into()),
    };
    Ok(match result.and(unborrow) {
        Ok(()) => SvcReply::default(),
        Err(error) => SvcReply::error(error),
    })
}
fn finish_receive(
    result: Result<(), KernelError>,
    index: i32,
    borrow: Option<BorrowedCommandBuffer>,
) -> Result<SvcReply, OperationError> {
    if let Some(borrow) = borrow {
        ignore_kernel_unborrow(borrow)?;
    }
    Ok(match result {
        Ok(()) => SvcReply::success(&[index as u64]),
        Err(error) => SvcReply::failure(error, &[index as u64]),
    })
}

fn ignore_kernel_unborrow(borrow: BorrowedCommandBuffer) -> Result<(), OperationError> {
    match borrow.finish_raw() {
        Ok(()) | Err(crate::PreparationError::Kernel(_)) => Ok(()),
        Err(error) => Err(error.into()),
    }
}

impl Process {
    pub(super) fn dispatch_ipc_svc(&self, current: &Thread, call: SvcCall) -> SvcOutcome {
        use SvcCall::*;
        match call {
            SendSyncRequest { handle } => self.svc_send_sync(
                current,
                handle,
                CommandBuffer::tls(current.tls_address),
                None,
            ),
            SendSyncRequestWithUserBuffer {
                message_ptr,
                message_size,
                handle,
            } => match self.borrow_command_buffer(message_ptr, message_size) {
                Ok((buffer, borrow)) => self.svc_send_sync(current, handle, buffer, Some(borrow)),
                Err(error) => SvcOutcome::from(Err(error)),
            },
            SendAsyncRequestWithUserBuffer {
                message_ptr,
                message_size,
                handle,
            } => SvcOutcome::from(self.svc_send_async(current, handle, message_ptr, message_size)),
            ReplyAndReceive {
                handles_ptr,
                handles_count,
                reply_target_handle,
                timeout,
            } => self.svc_reply_receive(
                current,
                ReceiveParameters {
                    address: handles_ptr,
                    count: handles_count,
                    reply: reply_target_handle,
                    timeout: timeout_increment(timeout),
                },
                CommandBuffer::tls(current.tls_address),
                None,
            ),
            ReplyAndReceiveWithUserBuffer {
                message_ptr,
                message_size,
                handles_ptr,
                handles_count,
                reply_target_handle,
                timeout,
            } => {
                if let Err(error) = self.validate_wait_handles(handles_ptr, handles_count, false) {
                    return SvcOutcome::Returned(SvcReply::error(error));
                }
                match self.borrow_reply_buffer(message_ptr, message_size) {
                    Ok((buffer, borrow)) => self.svc_reply_receive(
                        current,
                        ReceiveParameters {
                            address: handles_ptr,
                            count: handles_count,
                            reply: reply_target_handle,
                            timeout,
                        },
                        buffer,
                        Some(borrow),
                    ),
                    Err(error) => SvcOutcome::from(Err(error)),
                }
            }
            CreateSession { is_light, .. } => retirement_outcome(self.svc_create_session(is_light)),
            CreatePort {
                max_sessions,
                is_light,
                ..
            } => self.svc_create_port(max_sessions, is_light).into(),
            AcceptSession { port_handle } => {
                retirement_outcome(self.svc_accept_session(port_handle))
            }
            ConnectToNamedPort { name_ptr } => retirement_outcome(
                match self
                    .read_port_name(name_ptr)
                    .and_then(|name| self.kernel.named_ports.lookup(&name))
                {
                    Ok(port) => self.svc_connect_port(port, true),
                    Err(error) => Err(error.into()),
                },
            ),
            ConnectToPort { client_port_handle } => {
                let port = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<ClientPort>(client_port_handle as u32);
                retirement_outcome(match port {
                    Some(port) => self.svc_connect_port(port, false),
                    None => Err(KernelError::InvalidHandle.into()),
                })
            }
            ManageNamedPort {
                name_ptr,
                max_sessions,
            } => self.svc_manage_named_port(name_ptr, max_sessions).into(),
            _ => unreachable!("IPC dispatch received another service"),
        }
    }

    fn borrow_command_buffer(
        &self,
        address: u64,
        size: u64,
    ) -> Result<(CommandBuffer, BorrowedCommandBuffer), OperationError> {
        let buffer = CommandBuffer::user(address, size)?;
        let borrow = BorrowedCommandBuffer::new_raw(self.resources.memory.clone(), buffer)?;
        Ok((buffer, borrow))
    }

    fn borrow_reply_buffer(
        &self,
        address: u64,
        size: u64,
    ) -> Result<(CommandBuffer, BorrowedCommandBuffer), OperationError> {
        let buffer = CommandBuffer::user(address, size)?;
        if !memory::inside(&self.identity.layout.address_space, address, size) {
            return Err(KernelError::InvalidMemoryState.into());
        }
        let borrow = BorrowedCommandBuffer::new_raw(self.resources.memory.clone(), buffer)?;
        Ok((buffer, borrow))
    }

    fn svc_send_sync(
        &self,
        current: &Thread,
        handle: i32,
        buffer: CommandBuffer,
        mut borrow: Option<BorrowedCommandBuffer>,
    ) -> SvcOutcome {
        let result = (|| {
            let session = self
                .handles
                .lock()
                .unwrap()
                .get_typed::<ClientSession>(handle as u32)
                .ok_or(KernelError::InvalidHandle)?;
            let context = self.ipc_thread_context(current)?;
            Ok((session, context))
        })();
        let (session, context) = match result {
            Ok(value) => value,
            Err(error) => return SvcOutcome::from(finish_sync(Err(error), borrow)),
        };
        let mut scheduler = self.scheduler.lock().unwrap();
        let terminating = match scheduler.thread(current.id) {
            Ok(thread) => thread.termination_requested,
            Err(error) => {
                drop(scheduler);
                return SvcOutcome::from(finish_sync(Err(error), borrow));
            }
        };
        let admission = match session.begin_sync(&context, buffer, terminating) {
            Ok(admission) => admission,
            Err(error) => {
                drop(scheduler);
                return SvcOutcome::from(finish_sync(Err(error), borrow));
            }
        };
        let wait = scheduler.wait_external(current.id, -1, &|| self.now_ns());
        match wait {
            Ok(()) => {
                let ticket = admission.publish(&mut scheduler);
                drop(scheduler);
                let completion = match self.resume_thread_wait(current) {
                    Ok(completion) => completion,
                    Err(crate::ProcessError::Kernel(error)) => {
                        return SvcOutcome::from(finish_sync(Err(error), borrow));
                    }
                    Err(error) => {
                        if let Some(borrow) = &mut borrow {
                            borrow.mark_abandoned();
                        }
                        self.retain_fault_backing(Arc::new((ticket, borrow, session)));
                        return SvcOutcome::from(Err(error.into()));
                    }
                };
                let result = completion
                    .result
                    .and_then(|()| ticket.result().unwrap_or(Err(KernelError::InvalidState)));
                drop(session);
                SvcOutcome::from(finish_sync(result, borrow))
            }
            Err(SchedulerError::Kernel(error)) => {
                let unpublished = admission.discard();
                drop(scheduler);
                drop(unpublished);
                SvcOutcome::from(finish_sync(Err(error), borrow))
            }
            Err(error) => {
                let unpublished = admission.discard();
                drop(scheduler);
                drop(unpublished);
                // The fault bypasses the caller's unborrow step.
                if let Some(borrow) = &mut borrow {
                    borrow.mark_abandoned();
                }
                self.retain_fault_backing(Arc::new(borrow));
                SvcOutcome::from(Err(error.into()))
            }
        }
    }

    fn svc_send_async(
        &self,
        current: &Thread,
        handle: i32,
        address: u64,
        size: u64,
    ) -> Result<SvcReply, OperationError> {
        let (buffer, mut borrow) = self.borrow_command_buffer(address, size)?;
        let charge = match self.resources.resource_limit.reserve(Resource::Event, 1) {
            Ok(charge) => charge,
            Err(crate::ProcessError::Kernel(error)) => {
                ignore_kernel_unborrow(borrow)?;
                return Err(error.into());
            }
            Err(error) => {
                // A faulting resource reservation skips the asynchronous send's
                // returned-error unborrow tail, retaining the borrowed mapping.
                borrow.mark_abandoned();
                self.retain_fault_backing(Arc::new(borrow));
                return Err(error.into());
            }
        };
        let session = self
            .handles
            .lock()
            .unwrap()
            .get_typed::<ClientSession>(handle as u32);
        let Some(session) = session else {
            charge.release();
            ignore_kernel_unborrow(borrow)?;
            return Err(KernelError::InvalidHandle.into());
        };
        let context = match self.ipc_thread_context(current) {
            Ok(context) => context,
            Err(error) => {
                charge.release();
                ignore_kernel_unborrow(borrow)?;
                return Err(error.into());
            }
        };
        let (readable, writable) = event_pair(self.scheduler.wake());
        let completion = writable.clone();
        let event_handle = match self.handles.lock().unwrap().insert(Arc::new(readable)) {
            Ok(handle) => handle,
            Err(error) => {
                charge.release();
                ignore_kernel_unborrow(borrow)?;
                return Err(error.into());
            }
        };
        let mut scheduler = self.scheduler.lock().unwrap();
        let admission = session.begin_async(&context, buffer, completion);
        match admission {
            Ok(admission) => {
                let ticket = admission.publish(borrow, &mut scheduler);
                drop(scheduler);
                charge.detach();
                self.asynchronous_ipc.lock().unwrap().push(ticket.clone());
                drop(writable);
                Ok(SvcReply::success(&[u64::from(event_handle)]))
            }
            Err(error) => {
                drop(scheduler);
                let owner = self.handles.lock().unwrap().remove(event_handle);
                if let Some(owner) = owner {
                    // A readable event has no destruction step.
                    owner.abandon();
                }
                charge.release();
                ignore_kernel_unborrow(borrow)?;
                Ok(SvcReply::failure(error, &[u64::from(event_handle)]))
            }
        }
    }

    fn svc_reply_receive(
        &self,
        current: &Thread,
        parameters: ReceiveParameters,
        buffer: CommandBuffer,
        borrow: Option<BorrowedCommandBuffer>,
    ) -> SvcOutcome {
        let ReceiveParameters {
            address,
            count,
            reply,
            timeout,
        } = parameters;
        let handles = self.read_wait_handles(address, count, false);
        self.reply_receive_handles(current, handles, reply, timeout, buffer, borrow)
    }

    pub(crate) fn svc_reply_receive_handles(
        &self,
        current: &Thread,
        handles: &[u32],
        reply_target: i32,
        timeout: i64,
    ) -> SvcOutcome {
        self.reply_receive_handles(
            current,
            Ok(handles.to_vec()),
            reply_target,
            timeout,
            CommandBuffer::tls(current.tls_address),
            None,
        )
    }

    fn reply_receive_handles(
        &self,
        current: &Thread,
        handles: Result<Vec<u32>, KernelError>,
        reply: i32,
        timeout: i64,
        buffer: CommandBuffer,
        mut borrow: Option<BorrowedCommandBuffer>,
    ) -> SvcOutcome {
        let prepared = handles.and_then(|handles| {
            let (retained, objects) = self.resolve_wait_objects(&handles)?;
            Ok(ReceiveOperation {
                handles,
                _retained: retained,
                objects,
                buffer,
                borrow: None,
                timeout: timeout_increment(timeout),
            })
        });
        let mut pending = match prepared {
            Ok(pending) => pending,
            Err(error) => return SvcOutcome::from(finish_receive(Err(error), 0, borrow)),
        };
        pending.borrow = borrow.take();
        if reply == 0 {
            return self.wait_receive(current, pending);
        }
        let session = self
            .handles
            .lock()
            .unwrap()
            .get_typed::<ServerSession>(reply as u32);
        let result = match session {
            Some(session) => match self.ipc_thread_context(current) {
                Ok(context) => session.reply(&context, buffer),
                Err(error) => Err(IpcFailure::kernel(error)),
            },
            None => Err(IpcFailure::kernel(KernelError::InvalidHandle)),
        };
        match result {
            Ok(()) => self.wait_receive(current, pending),
            Err(failure) => self.receive_failure(current, failure, pending, None),
        }
    }

    fn wait_receive(&self, current: &Thread, pending: ReceiveOperation) -> SvcOutcome {
        loop {
            let wait = self.scheduler.lock().unwrap().wait_any(
                current.id,
                pending.objects.clone(),
                pending.timeout,
                &|| self.now_ns(),
            );
            let completion = match wait {
                Ok(WaitStart::Pending) => match self.resume_thread_wait(current) {
                    Ok(completion) => completion,
                    Err(crate::ProcessError::Kernel(error)) => WaitCompletion {
                        result: Err(error),
                        index: 0,
                    },
                    Err(error) => {
                        self.retain_fault_backing(Arc::new(pending));
                        return SvcOutcome::from(Err(error.into()));
                    }
                },
                Ok(WaitStart::Ready(completion)) => completion,
                Err(SchedulerError::Kernel(error)) => WaitCompletion {
                    result: Err(error),
                    index: 0,
                },
                Err(error) => {
                    self.retain_fault_backing(Arc::new(pending));
                    return SvcOutcome::from(Err(error.into()));
                }
            };
            let result = self.receive_result(current, &pending, &completion);
            if matches!(
                &result,
                Err(IpcFailure {
                    error: IpcError::Kernel(KernelError::NotFound),
                    ..
                })
            ) {
                continue;
            }
            return match result {
                Ok(progress) => {
                    self.complete_receive(current, pending, completion.index, Ok(progress))
                }
                Err(failure) => {
                    self.receive_failure(current, failure, pending, Some(completion.index))
                }
            };
        }
    }

    fn receive_result(
        &self,
        current: &Thread,
        pending: &ReceiveOperation,
        completion: &WaitCompletion,
    ) -> Result<(), IpcFailure> {
        let handles = &pending.handles;
        let buffer = pending.buffer;
        completion
            .result
            .map_err(IpcFailure::kernel)
            .and_then(|()| {
                let session = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<ServerSession>(handles[completion.index as usize]);
                match session {
                    Some(session) => session.receive(
                        &self
                            .ipc_thread_context(current)
                            .map_err(IpcFailure::kernel)?,
                        buffer,
                    ),
                    None => Ok(()),
                }
            })
    }

    fn complete_receive(
        &self,
        _current: &Thread,
        mut pending: ReceiveOperation,
        index: i32,
        result: Result<(), IpcError>,
    ) -> SvcOutcome {
        let result = match result {
            Ok(()) => Ok(()),
            Err(IpcError::Kernel(error)) => Err(error),
            Err(
                error @ (IpcError::Fault(_) | IpcError::Retirement(_) | IpcError::ResourceWait(_)),
            ) => {
                self.retain_fault_backing(Arc::new(pending));
                return SvcOutcome::from(Err(error.into()));
            }
        };
        SvcOutcome::from(finish_receive(result, index, pending.borrow.take()))
    }

    fn receive_failure(
        &self,
        current: &Thread,
        failure: IpcFailure,
        pending: ReceiveOperation,
        index: Option<i32>,
    ) -> SvcOutcome {
        match failure.error {
            IpcError::Kernel(KernelError::NotFound) if index.is_some() => {
                self.wait_receive(current, pending)
            }
            IpcError::Kernel(error) => self.complete_receive(
                current,
                pending,
                index.unwrap_or(0),
                Err(IpcError::Kernel(error)),
            ),
            error => {
                if let Some(backing) = failure.backing {
                    self.retain_fault_backing(backing);
                }
                self.retain_fault_backing(Arc::new(pending));
                SvcOutcome::from(Err(error.into()))
            }
        }
    }

    fn read_port_name(&self, address: u64) -> Result<String, KernelError> {
        if !memory::inside(&self.identity.layout.address_space, address, 12)
            || address.checked_add(12).is_none()
        {
            return Err(KernelError::UserCopyFailed);
        }
        let mut bytes = [0; 12];
        self.resources
            .memory
            .read(address, &mut bytes)
            .map_err(|_| KernelError::UserCopyFailed)?;
        let len = bytes.iter().position(|&byte| byte == 0).unwrap_or(12);
        if len > 11 {
            return Err(KernelError::MaximumExceeded);
        }
        Ok(bytes[..len]
            .iter()
            .map(|&byte| if byte <= 127 { byte as char } else { '?' })
            .collect())
    }

    fn svc_create_session(&self, light: bool) -> Result<SvcOutcome, OperationError> {
        let charge = self
            .resources
            .resource_limit
            .reserve(Resource::Session, 1)?;
        if light {
            charge.detach();
            let (server, client) = ipc::light_session_pair();
            let (reply, actions) = self.publish_session_handles(server, client);
            return Ok(self.release_svc_owners(actions, reply));
        }
        let resource = ipc::SessionResource::reserved(
            self.identity.clone(),
            charge,
            self.kernel.retirement_owner.clone(),
        );
        let (server, client) = ipc::session_pair(self.scheduler.wake(), Some(resource));
        let server_initial = crate::KernelReference::initial(server.clone());
        let client_initial = crate::KernelReference::initial(client.clone());
        let (reply, mut actions) = self.publish_session_handles(server, client);
        actions.push(server_initial.into_owned());
        actions.push(client_initial.into_owned());
        Ok(self.release_svc_owners(actions, reply))
    }

    fn publish_session_handles(
        &self,
        server: RetainedObject,
        client: RetainedObject,
    ) -> (SvcReply, Vec<crate::references::OwnedObject>) {
        let mut table = self.handles.lock().unwrap();
        let server = match table.insert(server) {
            Ok(handle) => handle,
            Err(error) => return (SvcReply::error(error), Vec::new()),
        };
        match table.insert(client) {
            Ok(client) => (
                SvcReply::success(&[u64::from(server), u64::from(client)]),
                Vec::new(),
            ),
            Err(error) => {
                let owner = table.remove(server);
                drop(table);
                (SvcReply::error(error), owner.into_iter().collect())
            }
        }
    }

    fn svc_create_port(&self, max: i32, light: bool) -> Result<SvcReply, OperationError> {
        if max < 1 {
            return Err(KernelError::MaximumExceeded.into());
        }
        let (server, client) = ipc::port_pair(self.scheduler.wake(), max as u32, light)?;
        let mut table = self.handles.lock().unwrap();
        let client = table.insert(client)?;
        match table.insert(server) {
            Ok(server) => Ok(SvcReply::success(&[u64::from(server), u64::from(client)])),
            Err(error) => {
                let owner = table.remove(client);
                drop(table);
                if let Some(owner) = owner {
                    // A client port has no destruction step.
                    owner.abandon();
                }
                Ok(SvcReply::failure(error, &[0, u64::from(client)]))
            }
        }
    }

    fn svc_accept_session(&self, handle: i32) -> Result<SvcOutcome, OperationError> {
        let port = self
            .handles
            .lock()
            .unwrap()
            .get_typed::<ServerPort>(handle as u32)
            .ok_or(KernelError::InvalidHandle)?;
        let reserved = self.handles.lock().unwrap().reserve()?;
        let session = if port.is_light() {
            port.accept_light()
                .map(|session| crate::OwnedObject::uncounted(session))
        } else {
            port.accept()
        };
        let mut table = self.handles.lock().unwrap();
        match session {
            Ok(session) => {
                table
                    .commit(reserved, session.backing())
                    .expect("new handle remains reserved");
                drop(table);
                Ok(self.release_svc_owners([session], SvcReply::success(&[u64::from(reserved)])))
            }
            Err(error) => {
                table.cancel(reserved).expect("new handle remains reserved");
                Ok(SvcOutcome::Returned(SvcReply::error(error)))
            }
        }
    }

    fn svc_connect_port(
        &self,
        port: Arc<ClientPort>,
        named: bool,
    ) -> Result<SvcOutcome, OperationError> {
        let reserved = self.handles.lock().unwrap().reserve()?;
        let result: Result<crate::OwnedObject, OperationError> = (|| {
            let charge = self
                .resources
                .resource_limit
                .reserve(Resource::Session, 1)?;
            if port.is_light() && !named {
                let client = port.connect_light()?;
                charge.detach();
                Ok(crate::OwnedObject::uncounted(client))
            } else {
                let resource = ipc::SessionResource::reserved(
                    self.identity.clone(),
                    charge,
                    self.kernel.retirement_owner.clone(),
                );
                let client = port.connect(Some(resource))?;
                Ok(crate::OwnedObject::initial(client))
            }
        })();
        let mut table = self.handles.lock().unwrap();
        match result {
            Ok(session) => {
                table
                    .commit(reserved, session.backing())
                    .expect("new handle remains reserved");
                drop(table);
                Ok(self.release_svc_owners([session], SvcReply::success(&[u64::from(reserved)])))
            }
            Err(OperationError::Kernel(error)) => {
                table.cancel(reserved).expect("new handle remains reserved");
                Ok(SvcOutcome::Returned(SvcReply::failure(
                    error,
                    &[if named { u64::from(reserved) } else { 0 }],
                )))
            }
            Err(error) => Err(error),
        }
    }

    fn svc_manage_named_port(&self, address: u64, max: i32) -> Result<SvcReply, OperationError> {
        let name = self.read_port_name(address)?;
        if max < 0 {
            return Err(KernelError::MaximumExceeded.into());
        }
        if max == 0 {
            return match self.kernel.named_ports.remove(&name) {
                Ok(()) => Ok(SvcReply::default()),
                Err(error) => Err(error.into()),
            };
        }
        let (server, client) = ipc::port_pair(self.scheduler.wake(), max as u32, false)?;
        let handle = self.handles.lock().unwrap().insert(server)?;
        match self.kernel.named_ports.register(&name, client) {
            Ok(()) => Ok(SvcReply::success(&[u64::from(handle)])),
            Err(error) => {
                let owner = self.handles.lock().unwrap().remove(handle);
                if let Some(owner) = owner {
                    // A server port has no destruction step.
                    owner.abandon();
                }
                Ok(SvcReply::failure(error, &[u64::from(handle)]))
            }
        }
    }
}
