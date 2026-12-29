use super::*;
use crate::SELF_THREAD_HANDLE;

pub(crate) struct CreatedThread {
    pub(crate) handle: u32,
    pub(crate) initial: crate::KernelReference,
}
pub(crate) struct CreateThreadFailure {
    pub(crate) error: ProcessError,
    pub(crate) initial: Option<crate::KernelReference>,
}

impl Process {
    pub(crate) fn thread_slot(
        &self,
        handle: u32,
        current: &Thread,
    ) -> Result<Arc<ThreadSlot>, KernelError> {
        if handle == SELF_THREAD_HANDLE {
            return self
                .threads
                .lock()
                .unwrap()
                .get(&current.id)
                .and_then(std::sync::Weak::upgrade)
                .ok_or(KernelError::InvalidHandle);
        }
        self.handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(handle)
            .ok_or(KernelError::InvalidHandle)
    }
    pub(crate) fn thread_identity(
        &self,
        handle: u32,
        current: &Thread,
    ) -> Result<Arc<ThreadIdentity>, KernelError> {
        self.thread_slot(handle, current)
            .map(|slot| slot.identity.clone())
    }
    /// Adds `slot` to the handle table and stores the handle in the thread's
    /// TLS. A failed store removes the handle again, so a failed creation
    /// leaves no handle behind.
    pub(super) fn insert_thread_handle(&self, slot: &Arc<ThreadSlot>) -> Result<u32, ProcessError> {
        let handle = self.handles.lock().unwrap().insert(slot.clone())?;
        if let Err(error) = slot.thread.tls_frame.write_current_thread_handle(handle) {
            let removed = self.handles.lock().unwrap().remove(handle);
            drop(removed);
            return Err(error.into());
        }
        Ok(handle)
    }

    pub(crate) fn create_thread_owned(
        &self,
        entry: u64,
        args: u64,
        stack: u64,
        priority: i32,
        core: i32,
    ) -> Result<CreatedThread, CreateThreadFailure> {
        let mut initial = None;
        let mut backing = None;
        let creation = (|| -> Result<u32, ProcessError> {
            let core = if core == -2 {
                i32::from(self.identity.metadata.default_cpu_id)
            } else {
                core
            };
            if !self.scheduler.platform().contains(core)
                || !self.identity.capabilities.permits_core(core as u32)
            {
                return Err(KernelError::InvalidCpuCore.into());
            }
            if !(0..64).contains(&priority)
                || !self.identity.capabilities.permits_priority(priority as u32)
            {
                return Err(KernelError::InvalidPriority.into());
            }
            let reservation = self.resources.resource_limit.reserve_timeout(
                Resource::Thread,
                1,
                std::time::Duration::from_millis(100),
            )?;
            let tls = match self.resources.allocate_tls() {
                Ok(tls) => tls,
                Err(error) => {
                    if !matches!(error, crate::PreparationError::Kernel(_)) {
                        reservation.abandon();
                    }
                    return Err(error.into());
                }
            };
            if let Err(error) = self.resources.memory.write(tls.0, &[0; 0x200]) {
                reservation.abandon();
                return Err(error.into());
            }
            let id = ThreadId(self.next_thread_id.fetch_add(1, Ordering::AcqRel));
            let identity = ThreadIdentity::new(
                id,
                self.config.process_id,
                self.resources.clone(),
                reservation,
                self.scheduler.wake(),
            );
            self.resources.attach_thread_tls(id, tls.0);
            let mode = self.identity.metadata.entry_mode();
            let slot = ThreadSlot::new(
                Thread::new(identity.clone(), mode, entry, args, stack, tls, 0),
                &self.kernel,
                &self.identity,
            );
            initial = Some(crate::KernelReference::initial(slot.clone()));
            backing = Some(slot.clone());
            {
                // Publish registration and current pause policy together so stop /
                // resume cannot enumerate between policy and slot publication.
                let mut scheduler = self.scheduler.lock().unwrap();
                let debug = self.debugger.lock().unwrap();
                scheduler.register_context(
                    id,
                    self.config.process_id,
                    priority as u8,
                    core as usize,
                    identity.control.clone(),
                    identity.scheduling.clone(),
                )?;
                scheduler.attach_termination_flag(id, identity.termination_requested.clone())?;
                if self.identity.paused.load(Ordering::Acquire) {
                    scheduler.suspend(id, crate::PauseReason::Process)?;
                }
                if debug.as_ref().is_some_and(|debug| debug.stopped) {
                    scheduler.suspend(id, crate::PauseReason::Thread)?;
                }
                self.threads
                    .lock()
                    .unwrap()
                    .insert(id, Arc::downgrade(&slot));
            }
            self.insert_thread_handle(&slot)
        })();
        match creation {
            Ok(handle) => Ok(CreatedThread {
                handle,
                initial: initial.take().unwrap(),
            }),
            Err(error) => {
                if !matches!(error, ProcessError::Kernel(_)) {
                    if let Some(slot) = backing {
                        self.retain_fault_backing(slot);
                    }
                    if let Some(reference) = initial.take() {
                        reference.abandon();
                    }
                }
                Err(CreateThreadFailure { error, initial })
            }
        }
    }
    #[cfg(test)]
    pub(crate) fn create_thread(
        &self,
        entry: u64,
        args: u64,
        stack: u64,
        priority: i32,
        core: i32,
    ) -> Result<u32, ProcessError> {
        let creation = self.create_thread_owned(entry, args, stack, priority, core);
        let (result, initial) = match creation {
            Ok(created) => (Ok(created.handle), Some(created.initial)),
            Err(failure) => (Err(failure.error), failure.initial),
        };
        if let Some(initial) = initial {
            initial.release(&crate::references::RetirementContext::native())?;
        }
        result
    }
    pub(crate) fn start_thread(&self, slot: Arc<ThreadSlot>) -> Result<(), ProcessError> {
        if Arc::ptr_eq(&self.identity, &slot.owner) {
            return self.publish_thread_start(slot, false);
        }
        // A transferred handle starts its creating owner's native continuation,
        // with that owner's memory, environment and lifecycle ownership.
        let owner = slot
            .owner
            .execution
            .get()
            .and_then(std::sync::Weak::upgrade)
            .ok_or(KernelError::InvalidState)?;
        owner.publish_thread_start(slot, false)
    }
    pub(super) fn publish_thread_start(
        &self,
        slot: Arc<ThreadSlot>,
        hosted: bool,
    ) -> Result<(), ProcessError> {
        let id = slot.identity.id;
        let mut scheduler = self.scheduler.lock().unwrap();
        scheduler.start(id)?;
        {
            let mut running = self.running.lock().unwrap();
            running
                .references
                .insert(id, crate::KernelReference::retain(slot.clone()));
            running.slots.insert(id, slot.clone());
        }
        if !hosted {
            if let Err(error) = self.start_guest_native(slot.clone()) {
                // A failed native owner cannot remain selected ahead of the
                // caller that must propagate the creation fault.
                scheduler.suspend(id, crate::PauseReason::Backtrace)?;
                *self.teardown_stopped.lock().unwrap() = true;
                return Err(error);
            }
            if self.admission_open.load(Ordering::Acquire) {
                slot.identity.scheduling.make_ready();
            }
        }
        drop(scheduler);
        Ok(())
    }
    pub(super) fn exit_thread_with_identity(
        &self,
        id: ThreadId,
        identity: Option<Arc<ThreadIdentity>>,
    ) {
        let context = self.owner_retirement_context();
        self.exit_thread_with_context(id, identity, context);
    }
    pub(crate) fn exit_thread_with_context(
        &self,
        id: ThreadId,
        identity: Option<Arc<ThreadIdentity>>,
        context: crate::references::RetirementContext,
    ) {
        if let Some(action) = self.prepare_thread_exit(id, identity) {
            let result = action.release(&context);
            if let Err(error) = result {
                let halt = match error {
                    crate::KernelRetirementFault::Process(ProcessError::Termination(halt)) => halt,
                    error => Arc::new(ProcessHalt::Retirement(error)),
                };
                self.halt.select(halt);
            }
        }
    }

    pub(crate) fn prepare_thread_exit(
        &self,
        id: ThreadId,
        identity: Option<Arc<ThreadIdentity>>,
    ) -> Option<crate::references::OwnedObject> {
        if let Some(identity) = &identity {
            identity.release_available();
        }
        let first_exit = {
            let mut scheduler = self.scheduler.lock().unwrap();
            match scheduler.exit(id) {
                Ok(()) => {}
                Err(crate::SchedulerError::Kernel(KernelError::InvalidHandle))
                    if identity
                        .as_ref()
                        .is_some_and(|identity| identity.has_exited()) => {}
                Err(error) => {
                    let displaced = self.halt.replace(Arc::new(ProcessHalt::Scheduler(error)));
                    drop(scheduler);
                    drop(displaced);
                    return None;
                }
            }
            let first = identity.is_none_or(|identity| identity.exit(&mut scheduler));
            scheduler.notify_process(self.identity.id);
            first
        };
        // Admission is decremented on every Exit, but only the first Exit, chosen
        // inside the critical section, drops the running reference.
        if !first_exit {
            return None;
        }
        let (slot, reference) = {
            let mut running = self.running.lock().unwrap();
            (running.slots.remove(&id), running.references.remove(&id))
        };
        drop(slot);
        if let Some(reference) = reference {
            return Some(reference.into_owned());
        }
        None
    }
    pub(crate) fn post_syscall(&self, thread: &Thread) {
        // Post-SVC handling rechecks termination inside the transaction;
        // the real leave applies force pauses and may block this native stack.
        // The transaction is skipped when it would find nothing to do.
        if self.halt.is_present() {
            return;
        }
        if thread
            .identity
            .termination_requested
            .load(Ordering::Acquire)
        {
            self.exit_thread_with_identity(thread.id, Some(thread.identity.clone()));
            return;
        }
        if !self.scheduler.leave_may_switch() {
            return;
        }
        let result = {
            let mut scheduler = self.scheduler.lock().unwrap();
            if thread
                .identity
                .termination_requested
                .load(Ordering::Acquire)
            {
                None
            } else {
                Some(scheduler.combine_force_pause(thread.id))
            }
        };
        match result {
            None if !self.halt.is_present() => {
                self.exit_thread_with_identity(thread.id, Some(thread.identity.clone()));
            }
            Some(Err(error)) => {
                drop(self.halt.replace(Arc::new(ProcessHalt::Scheduler(error))));
            }
            _ => {}
        }
    }
    pub(super) fn reclaim_expired_thread(&self, slot: &ThreadSlot) {
        {
            let mut scheduler = self.scheduler.lock().unwrap();
            let mut threads = self.threads.lock().unwrap();
            let id = slot.identity.id;
            if !threads
                .get(&id)
                .is_some_and(|weak| std::ptr::eq(weak.as_ptr(), slot))
            {
                return;
            }
            match scheduler.thread(id) {
                Ok(thread) if Arc::ptr_eq(&thread.context, &slot.identity.scheduling) => {
                    // Backing expiry removes metadata; logical Destroy already
                    // handled mutex waiters and kernel reference decrements.
                    if let Err(error) = scheduler.unregister(id) {
                        self.halt
                            .select(Arc::new(ProcessHalt::Scheduler(error.into())));
                        return;
                    }
                }
                Err(KernelError::InvalidHandle) => {}
                _ => return,
            }
            threads.remove(&id);
        }
    }
    pub(crate) fn pin_for_user_scheduling(
        &self,
        thread: &Thread,
        core: usize,
    ) -> Result<(), ProcessError> {
        // The physical view needs neither the process memory lock nor guest
        // permissions, so this runs safely under the registry and process
        // locks while a memory writer waits.
        let mut bytes = [0; 2];
        thread.tls_frame.read(0x100, &mut bytes)?;
        if u16::from_le_bytes(bytes) != 0 {
            let mut scheduler = self.scheduler.lock().unwrap();
            if scheduler
                .pinned_thread(self.config.process_id, core)
                .is_none()
            {
                scheduler.pin(
                    thread.id,
                    core,
                    self.identity.capabilities.allowed_priorities,
                )?;
                thread.tls_frame.write(0x102, &[1, 0])?;
                drop(scheduler);
            }
        }
        Ok(())
    }
}

impl Process {
    pub(crate) fn ipc_context(&self) -> Arc<crate::ipc::IpcProcessContext> {
        crate::ipc::IpcProcessContext::new(
            self.config.process_id,
            self.resources.memory.clone(),
            self.identity.clone(),
            &self.handles,
        )
    }
    pub(crate) fn ipc_thread_context(
        &self,
        current: &Thread,
    ) -> Result<crate::ipc::IpcThreadContext, KernelError> {
        let slot = self
            .threads
            .lock()
            .unwrap()
            .get(&current.id)
            .and_then(std::sync::Weak::upgrade)
            .ok_or(KernelError::InvalidState)?;
        Ok(crate::ipc::IpcThreadContext {
            process: self.ipc_context(),
            thread_id: current.id.0,
            thread_object: slot,
            termination_requested: current.identity.termination_requested.clone(),
            tls_address: current.tls_address,
        })
    }
}
