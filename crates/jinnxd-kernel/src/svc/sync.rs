use super::{SvcCall, SvcOutcome, SvcReply, memory, outcome::OperationError};
use crate::{
    KernelError, OwnedObject, Process, ProcessIdentity, RetainedObject, ThreadSlot,
    arbitration::{AddressWait, ArbitrationType, SignalType, UserMutex},
    ipc::{ClientPort, ClientSession, ServerPort, ServerSession},
    scheduler::{WaitCompletion, WaitStart},
    synchronization::{ReadableEvent, SyncObject, WritableEvent, event_pair},
    thread::Thread,
};
use jinnxd_memory::GuestMemory;
use std::sync::Arc;

pub(super) fn timeout_increment(timeout: i64) -> i64 {
    if timeout > 0 {
        timeout.wrapping_add(105)
    } else {
        timeout
    }
}

fn wait_reply(completion: WaitCompletion) -> SvcReply {
    let outputs = [completion.index as u64];
    match completion.result {
        Ok(()) | Err(KernelError::PortRemoteClosed) => SvcReply::success(&outputs),
        Err(error) => SvcReply::failure(error, &outputs),
    }
}

pub(super) fn waitable(object: &RetainedObject) -> Option<Arc<SyncObject>> {
    if let Ok(event) = object.clone().downcast::<ReadableEvent>() {
        return Some(event.wait_source());
    }
    if let Ok(thread) = object.clone().downcast::<ThreadSlot>() {
        return Some(thread.identity.exited());
    }
    if let Ok(process) = object.clone().downcast::<ProcessIdentity>() {
        return Some(process.wait_source());
    }
    if let Ok(port) = object.clone().downcast::<ClientPort>() {
        return Some(port.readiness());
    }
    if let Ok(session) = object.clone().downcast::<ClientSession>() {
        return Some(session.readiness());
    }
    if let Ok(port) = object.clone().downcast::<ServerPort>() {
        return Some(port.readiness());
    }
    if let Ok(session) = object.clone().downcast::<ServerSession>() {
        return Some(session.readiness());
    }
    None
}

/// `WaitForAddress`'s 64-bit equality wait, which needs an 8-byte aligned word.
const WAIT_IF_EQUAL_64: i32 = 3;

fn arbitration_address(address: u64) -> Result<(), KernelError> {
    if address.wrapping_add(0x10_0000_0000) < 0xf_ffff_f000 {
        return Err(KernelError::InvalidMemoryState);
    }
    if address & 3 != 0 {
        return Err(KernelError::InvalidAddress);
    }
    Ok(())
}

impl Process {
    pub(super) fn resolve_wait_objects(
        &self,
        handles: &[u32],
    ) -> Result<(Vec<RetainedObject>, Vec<Arc<SyncObject>>), KernelError> {
        let table = self.handles.lock().unwrap();
        let mut retained = Vec::with_capacity(handles.len());
        let mut objects = Vec::with_capacity(handles.len());
        for &handle in handles {
            let object = table.get(handle).ok_or(KernelError::InvalidHandle)?;
            objects.push(waitable(&object).ok_or(KernelError::InvalidHandle)?);
            retained.push(object);
        }
        Ok((retained, objects))
    }

    pub(super) fn validate_wait_handles(
        &self,
        address: u64,
        count: i32,
        allow_empty_address: bool,
    ) -> Result<(), KernelError> {
        if count as u32 > 64 {
            return Err(KernelError::MaximumExceeded);
        }
        if count == 0 && allow_empty_address {
            return Ok(());
        }
        let size = count as u64 * 4;
        if !memory::inside(&self.identity.layout.address_space, address, size)
            || address.wrapping_add(size) < address
        {
            return Err(KernelError::UserCopyFailed);
        }
        Ok(())
    }

    pub(super) fn read_wait_handles(
        &self,
        address: u64,
        count: i32,
        allow_empty_address: bool,
    ) -> Result<Vec<u32>, KernelError> {
        self.validate_wait_handles(address, count, allow_empty_address)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        let mut bytes = vec![0; count as usize * 4];
        self.resources
            .memory
            .read(address, &mut bytes)
            .map_err(|_| KernelError::UserCopyFailed)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
            .collect())
    }

    pub(super) fn dispatch_sync_svc(&self, current: &Thread, call: SvcCall) -> SvcOutcome {
        if let SvcCall::WaitSynchronization {
            handles_ptr,
            handles_count,
            timeout,
        } = call
        {
            return self.svc_wait_synchronization(current, handles_ptr, handles_count, timeout);
        }
        match self.sync_operation(current, call) {
            Ok(true) => self
                .resume_thread_wait(current)
                .map_err(OperationError::from)
                .and_then(|completion| {
                    completion
                        .result
                        .map(|()| SvcReply::default())
                        .map_err(Into::into)
                })
                .into(),
            Ok(_) => SvcOutcome::Returned(SvcReply::default()),
            Err(error) => SvcOutcome::from(Err(error)),
        }
    }

    fn sync_operation(&self, current: &Thread, call: SvcCall) -> Result<bool, OperationError> {
        use SvcCall::*;
        match call {
            CreateEvent {} => {
                unreachable!("event creation returns handles through dedicated dispatch")
            }
            SignalEvent { handle } => {
                let event = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<WritableEvent>(handle as u32)
                    .ok_or(KernelError::InvalidHandle)?;
                event.signal();
            }
            ClearEvent { handle } => {
                let (writable, readable) = {
                    let table = self.handles.lock().unwrap();
                    (
                        table.get_typed::<WritableEvent>(handle as u32),
                        table.get_typed::<ReadableEvent>(handle as u32),
                    )
                };
                if let Some(event) = writable {
                    event.clear();
                } else if let Some(event) = readable {
                    event.clear();
                } else {
                    return Err(KernelError::InvalidHandle.into());
                }
            }
            ResetSignal { handle } => {
                let event = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<ReadableEvent>(handle as u32);
                if let Some(event) = event {
                    event.clear_if_signaled()?;
                } else {
                    self.process_identity(handle as u32, true)?.clear_signal()?;
                }
            }
            CancelSynchronization { handle } => {
                let target = self.thread_identity(handle as u32, current)?;
                self.scheduler
                    .lock()
                    .unwrap()
                    .cancel_synchronization(target.id)?;
            }
            ArbitrateLock {
                owner_handle,
                mutex_address,
                requester_handle,
            } => {
                arbitration_address(mutex_address)?;
                let owner = self
                    .handles
                    .lock()
                    .unwrap()
                    .get_typed::<ThreadSlot>(owner_handle as u32)
                    .map(|thread| thread.identity.id);
                return Ok(self.scheduler.lock().unwrap().arbitrate_lock(
                    current.id,
                    owner,
                    owner_handle as u32,
                    UserMutex {
                        address: mutex_address,
                        handle: requester_handle as u32,
                    },
                    &self.resources.memory,
                    &|| self.now_ns(),
                )?);
            }
            ArbitrateUnlock { mutex_address } => {
                arbitration_address(mutex_address)?;
                self.scheduler.lock().unwrap().arbitrate_unlock(
                    current.id,
                    mutex_address,
                    &self.resources.memory,
                )?;
            }
            WaitProcessWideKeyAtomic {
                mutex_address,
                cond_var_address,
                handle,
                timeout,
            } => {
                arbitration_address(mutex_address)?;
                return Ok(self.scheduler.lock().unwrap().wait_process_wide_key(
                    current.id,
                    UserMutex {
                        address: mutex_address,
                        handle: handle as u32,
                    },
                    cond_var_address,
                    timeout_increment(timeout),
                    &self.resources.memory,
                    &|| self.now_ns(),
                )?);
            }
            SignalProcessWideKey { address, count } => {
                let table = self.handles.clone();
                self.scheduler
                    .lock()
                    .unwrap()
                    .signal_process_wide_key_from(
                        self.identity.id,
                        Some(current.id),
                        address,
                        count,
                        &self.resources.memory,
                        |handle| {
                            table
                                .lock()
                                .unwrap()
                                .get_typed::<ThreadSlot>(handle)
                                .map(|slot| slot.identity.id)
                        },
                    )?;
            }
            WaitForAddress {
                address,
                kind,
                value,
                timeout,
            } => {
                arbitration_address(address)?;
                if kind == WAIT_IF_EQUAL_64 && address % 8 != 0 {
                    return Err(KernelError::InvalidAddress.into());
                }
                let kind = match kind {
                    0 => ArbitrationType::LessThan,
                    1 => ArbitrationType::DecrementAndLessThan,
                    2 => ArbitrationType::Equal,
                    WAIT_IF_EQUAL_64 => ArbitrationType::Equal64,
                    _ => return Err(KernelError::InvalidEnumValue.into()),
                };
                // A64 passes the whole register; A32 passes one 32-bit register.
                let value = value as i64;
                return Ok(self.scheduler.lock().unwrap().wait_address(
                    current.id,
                    address,
                    AddressWait { kind, value },
                    timeout_increment(timeout),
                    &self.resources.memory,
                    &|| self.now_ns(),
                )?);
            }
            SignalToAddress {
                address,
                kind,
                value,
                count,
            } => {
                arbitration_address(address)?;
                let kind = match kind {
                    0 => SignalType::Signal,
                    1 => SignalType::IncrementIfEqual,
                    2 => SignalType::ModifyIfEqual,
                    _ => return Err(KernelError::InvalidEnumValue.into()),
                };
                self.scheduler.lock().unwrap().signal_address(
                    self.identity.id,
                    address,
                    kind,
                    value,
                    count,
                    &self.resources.memory,
                )?;
            }
            _ => unreachable!("synchronization dispatch received another service"),
        }
        Ok(false)
    }

    fn svc_wait_synchronization(
        &self,
        current: &Thread,
        address: u64,
        count: i32,
        timeout: i64,
    ) -> SvcOutcome {
        let handles = match self.read_wait_handles(address, count, true) {
            Ok(handles) => handles,
            Err(error) => return SvcOutcome::Returned(SvcReply::error(error)),
        };
        self.svc_wait_synchronization_handles(current, &handles, timeout)
    }

    pub(crate) fn svc_wait_synchronization_handles(
        &self,
        current: &Thread,
        handles: &[u32],
        timeout: i64,
    ) -> SvcOutcome {
        if handles.len() > 64 {
            return SvcOutcome::Returned(SvcReply::error(KernelError::MaximumExceeded));
        }
        let mut retained = Vec::with_capacity(handles.len());
        let objects = match self.resolve_counted_wait_objects(handles, &mut retained) {
            Ok(objects) => objects,
            Err(error) => {
                return self.release_wait_owners(current, retained, SvcReply::error(error));
            }
        };
        let wait = self.scheduler.lock().unwrap().wait_any(
            current.id,
            objects,
            timeout_increment(timeout),
            &|| self.now_ns(),
        );
        let completion = match wait {
            Ok(WaitStart::Ready(completion)) => Ok(completion),
            Ok(WaitStart::Pending) => self.resume_thread_wait(current),
            Err(error) => Err(error.into()),
        };
        match completion {
            Ok(completion) => self.release_wait_owners(current, retained, wait_reply(completion)),
            Err(crate::ProcessError::Kernel(error)) => {
                self.release_wait_owners(current, retained, SvcReply::error(error))
            }
            Err(error) => {
                // A fault in the wait skips all object decrements.
                for owner in retained {
                    self.retain_fault_backing(owner.backing());
                    owner.abandon();
                }
                SvcOutcome::from(Err(error.into()))
            }
        }
    }

    fn resolve_counted_wait_objects(
        &self,
        handles: &[u32],
        retained: &mut Vec<OwnedObject>,
    ) -> Result<Vec<Arc<SyncObject>>, KernelError> {
        let table = self.handles.lock().unwrap();
        let mut objects = Vec::with_capacity(handles.len());
        for &handle in handles {
            let object = table.get(handle).ok_or(KernelError::InvalidHandle)?;
            objects.push(waitable(&object).ok_or(KernelError::InvalidHandle)?);
            retained.push(table.retain_lookup(handle).expect("validated wait handle"));
        }
        Ok(objects)
    }

    fn release_wait_owners(
        &self,
        _current: &Thread,
        retained: Vec<OwnedObject>,
        reply: SvcReply,
    ) -> SvcOutcome {
        self.release_svc_owners(retained, reply)
    }

    pub(super) fn svc_create_event(&self) -> Result<SvcReply, OperationError> {
        let (readable, writable) = event_pair(self.scheduler.wake());
        let mut table = self.handles.lock().unwrap();
        let writable = match table.insert(Arc::new(writable)) {
            Ok(handle) => handle,
            Err(error) => return Ok(SvcReply::error(error)),
        };
        match table.insert(Arc::new(readable)) {
            Ok(readable) => Ok(SvcReply::success(&[
                u64::from(writable),
                u64::from(readable),
            ])),
            Err(error) => {
                let owner = table.remove(writable);
                drop(table);
                if let Some(owner) = owner {
                    // A writable event has no destruction step.
                    owner.abandon();
                }
                Ok(SvcReply::failure(error, &[u64::from(writable), 0]))
            }
        }
    }
}
