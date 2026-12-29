use super::{SvcCall, SvcOutcome, SvcReply, outcome::OperationError};
use crate::{KernelError, Process, ThreadSlot, thread::Thread};
use jinnxd_memory::GuestMemory;

impl Process {
    pub(super) fn dispatch_thread_svc(&self, current: &Thread, call: SvcCall) -> SvcOutcome {
        if let SvcCall::StartThread { handle } = call {
            let target = match self.thread_slot(handle as u32, current) {
                Ok(target) => target,
                Err(error) => return SvcOutcome::from(Err(error.into())),
            };
            let temporary = crate::KernelReference::retain(target.clone());
            return match self.start_thread(target.clone()) {
                Ok(()) => self.release_svc_owners([temporary.into_owned()], SvcReply::default()),
                Err(crate::ProcessError::Kernel(error)) => {
                    self.release_svc_owners([temporary.into_owned()], SvcReply::error(error))
                }
                Err(error) => {
                    self.retain_fault_backing(target);
                    temporary.abandon();
                    SvcOutcome::from(Err(error.into()))
                }
            };
        }
        if let SvcCall::SleepThread { timeout } = call {
            let result = if timeout > 0 {
                self.scheduler.lock().unwrap().sleep_timeout(
                    current.id,
                    super::sync::timeout_increment(timeout),
                    &|| self.now_ns(),
                )
            } else {
                self.scheduler
                    .lock()
                    .unwrap()
                    .yield_thread(current.id, timeout)
                    .map_err(crate::SchedulerError::from)
            };
            return match result {
                Ok(()) if timeout > 0 => self
                    .resume_thread_wait(current)
                    .map(|_| SvcReply::default())
                    .map_err(OperationError::from)
                    .into(),
                Ok(()) => SvcOutcome::Returned(SvcReply::default()),
                Err(error) => SvcOutcome::from(Err(error.into())),
            };
        }
        if let SvcCall::GetThreadContext3 { address, handle } = call {
            return self.svc_thread_context(current, address, handle);
        }
        if let SvcCall::SetThreadActivity { handle, pause } = call {
            return self.svc_thread_activity(current, handle, pause);
        }
        if let SvcCall::CreateThread {
            entrypoint,
            args_ptr,
            stack_top,
            priority,
            cpu_core,
        } = call
        {
            return match self
                .create_thread_owned(entrypoint, args_ptr, stack_top, priority, cpu_core)
            {
                Ok(created) => self.release_svc_owners(
                    [created.initial.into_owned()],
                    SvcReply::success(&[u64::from(created.handle)]),
                ),
                Err(failure) => match failure.initial {
                    Some(initial) => self.svc_cleanup(initial.into_owned(), failure.error.into()),
                    None => SvcOutcome::from(Err(failure.error.into())),
                },
            };
        }

        if let SvcCall::SetThreadCoreMask { handle, .. } = call {
            let reply = match self.thread_operation(current, call) {
                Ok(reply) => reply,
                Err(error) => return SvcOutcome::from(Err(error)),
            };
            let target = self
                .handles
                .lock()
                .unwrap()
                .get_typed::<ThreadSlot>(handle as u32);
            let Some(target) = target else {
                return SvcOutcome::Returned(reply);
            };
            self.wait_for_target(
                current,
                &target,
                crate::Scheduler::affinity_is_complete,
                false,
            )
            .map(|()| reply)
            .into()
        } else {
            self.thread_operation(current, call).into()
        }
    }

    fn thread_operation(
        &self,
        current: &Thread,
        call: SvcCall,
    ) -> Result<SvcReply, OperationError> {
        use SvcCall::*;
        match call {
            CreateThread { .. } => {
                unreachable!("thread creation is dispatched with resource waits")
            }
            StartThread { .. } => unreachable!("thread start is dispatched with its counted owner"),
            GetThreadPriority { handle } => {
                let target = self.thread_identity(handle as u32, current)?;
                let priority = self
                    .scheduler
                    .lock()
                    .unwrap()
                    .thread(target.id)?
                    .dynamic_priority;
                Ok(SvcReply::success(&[priority as u64]))
            }
            SetThreadPriority { handle, priority } => {
                let target = self.thread_identity(handle as u32, current)?;
                self.scheduler.lock().unwrap().set_priority(
                    target.id,
                    priority,
                    Some(current.id),
                )?;
                Ok(SvcReply::default())
            }
            GetThreadCoreMask { handle } => {
                let target = self.thread_identity(handle as u32, current)?;
                let scheduler = self.scheduler.lock().unwrap();
                let thread = scheduler.thread(target.id)?;
                Ok(SvcReply::success(&[
                    thread.preferred_core as u64,
                    thread.affinity,
                ]))
            }
            SetThreadCoreMask {
                handle,
                mut preferred_core,
                mut affinity_mask,
            } => {
                if preferred_core == -2 {
                    preferred_core = i32::from(self.identity.metadata.default_cpu_id);
                    affinity_mask = 1 << preferred_core;
                } else {
                    if affinity_mask & !self.identity.capabilities.allowed_cpu_cores != 0 {
                        return Err(KernelError::InvalidCpuCore.into());
                    }
                    if affinity_mask == 0 {
                        return Err(KernelError::InvalidCombination.into());
                    }
                    if !self.scheduler.platform().contains(preferred_core) {
                        if (preferred_core | 2) != -1 {
                            return Err(KernelError::InvalidCpuCore.into());
                        }
                    } else if affinity_mask & (1 << preferred_core) == 0 {
                        return Err(KernelError::InvalidCombination.into());
                    }
                }
                let target = self.thread_identity(handle as u32, current)?;
                self.scheduler.lock().unwrap().set_affinity(
                    target.id,
                    preferred_core,
                    affinity_mask,
                )?;
                Ok(SvcReply::default())
            }
            GetCurrentProcessorNumber {} => {
                let core = self.scheduler.lock().unwrap().calling_core(current.id)?;
                Ok(SvcReply {
                    result: core as u64,
                    outputs: [0; 2],
                })
            }
            GetThreadId { handle } => {
                let target = self.thread_identity(handle as u32, current)?;
                Ok(SvcReply::success(&[target.id.0]))
            }
            SynchronizePreemptionState {} => {
                let mut scheduler = self.scheduler.lock().unwrap();
                if scheduler.thread(current.id)?.pinned.is_some() {
                    // Under the scheduler lock: the TLS frame needs no memory lock.
                    current.tls_frame.write(0x102, &[0, 0])?;
                    scheduler.unpin(current.id)?;
                }
                Ok(SvcReply::default())
            }
            _ => unreachable!("thread dispatch received another service"),
        }
    }

    #[expect(
        unsafe_code,
        reason = "the retained scheduler transaction excludes execution during context capture"
    )]
    fn svc_thread_context(&self, current: &Thread, address: u64, handle: i32) -> SvcOutcome {
        let target = match self
            .handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(handle as u32)
        {
            Some(target) if target.identity.process_id == self.identity.id => target,
            _ => return SvcOutcome::Returned(SvcReply::error(KernelError::InvalidHandle)),
        };
        if target.identity.id == current.id {
            return SvcOutcome::Returned(SvcReply::error(KernelError::InvalidThread));
        }
        let bytes = loop {
            let scheduler = self.scheduler.lock().unwrap();
            match scheduler.is_context_available(target.identity.id) {
                Err(error) => return SvcOutcome::Returned(SvcReply::error(error)),
                Ok(false) => {
                    drop(scheduler);
                    if let Err(error) = self.check_wait_progress() {
                        return SvcOutcome::from(Err(error.into()));
                    }
                    continue;
                }
                Ok(true) => {}
            }
            if scheduler
                .thread(target.identity.id)
                .unwrap()
                .termination_requested
            {
                break [0; 800];
            }
            if !target.identity.scheduling.is_halted() {
                drop(scheduler);
                if let Err(error) = self.check_wait_progress() {
                    return SvcOutcome::from(Err(error.into()));
                }
                continue;
            }
            let now = self.now_ns();
            let mut cache = target.thread.context_cache.lock().unwrap();
            // SAFETY: The retained scheduler guard and effective-pause/halt predicate exclude
            // native access through this short snapshot read.
            break unsafe {
                target
                    .thread
                    .context
                    .with(|context| cache.capture(&context.architectural_state(), now))
            };
        };
        SvcOutcome::Returned(match self.resources.memory.write(address, &bytes) {
            Ok(()) => SvcReply::default(),
            Err(_) => SvcReply::error(KernelError::InvalidMemoryState),
        })
    }

    fn svc_thread_activity(&self, current: &Thread, handle: i32, pause: bool) -> SvcOutcome {
        let target = match self
            .handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(handle as u32)
        {
            Some(target) if target.identity.process_id == self.identity.id => target,
            _ => return SvcOutcome::Returned(SvcReply::error(KernelError::InvalidHandle)),
        };
        if target.identity.id == current.id {
            return SvcOutcome::Returned(SvcReply::error(KernelError::InvalidThread));
        }
        let result = self
            .scheduler
            .lock()
            .unwrap()
            .set_activity(target.identity.id, pause);
        if let Err(error) = result {
            return SvcOutcome::from(Err(error.into()));
        }
        if pause {
            return self
                .wait_for_target(
                    current,
                    &target,
                    crate::Scheduler::activity_is_complete,
                    true,
                )
                .map(|()| SvcReply::default())
                .into();
        }
        SvcOutcome::Returned(SvcReply::default())
    }
    /// The caller repeatedly leaves and re-enters the critical section while the
    /// target is running. Only a pinned target pauses the caller itself.
    fn wait_for_target(
        &self,
        current: &Thread,
        target: &ThreadSlot,
        complete: fn(&crate::Scheduler, crate::ThreadId) -> Result<bool, KernelError>,
        require_halted: bool,
    ) -> Result<(), OperationError> {
        loop {
            self.check_wait_progress()?;
            let mut scheduler = self.scheduler.lock().unwrap();
            let target_id = target.identity.id;
            if scheduler.thread(target_id)?.termination_requested {
                return Ok(());
            }
            if complete(&scheduler, target_id)?
                && (!require_halted || target.identity.scheduling.is_halted())
            {
                return Ok(());
            }
            if scheduler.thread(target_id)?.pinned.is_some() {
                scheduler.block_on_pinned_target(current.id, target_id, &|| self.now_ns())?;
                drop(scheduler);
                self.resume_thread_wait(current)?;
                return Ok(());
            }
        }
    }
}
