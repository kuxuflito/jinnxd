use super::*;
use crate::svc::{SvcOutcome, SvcReply};

struct TerminationCompletion<'a>(&'a Process);
impl Drop for TerminationCompletion<'_> {
    fn drop(&mut self) {
        self.0.termination_complete.set();
        self.0.identity.event.notify();
        let halt = self.0.halt.lock().unwrap().clone();
        if let Some(halt) = halt {
            if !self.0.halt_notified.swap(true, Ordering::AcqRel) {
                self.0.notify_execution(ProcessNotification::Halted {
                    process_id: self.0.identity.id,
                    halt,
                });
            }
        } else if self.0.status() == ProcessStatus::Exited
            && !self.0.exit_notified.swap(true, Ordering::AcqRel)
        {
            self.0.notify_execution(ProcessNotification::Exited {
                process_id: self.0.identity.id,
            });
        }
    }
}
/// Who requests a process's termination, which decides the halts that
/// fail the request.
#[derive(Clone, Copy)]
pub(crate) enum TerminationRequest {
    /// TerminateProcess or the host: any halt fails the request.
    Caller,
    /// The last thread's retirement. A termination already admitted owns
    /// its faults and completes the request, so only a halt from before
    /// admission fails it.
    LastThread,
}
impl Process {
    /// Admits termination, or returns `false` when it is already admitted.
    /// The halt check that `request` selects shares the admission's critical
    /// section: a terminator halts the process only after it is admitted, so
    /// a halt seen while the status is Started is not that terminator's.
    fn admit_termination(&self, request: Option<TerminationRequest>) -> Result<bool, ProcessError> {
        {
            let _admission = self.identity.lifecycle.lock().unwrap();
            let halted = || self.halt().map(ProcessError::Termination);
            if let Some(TerminationRequest::Caller) = request
                && let Some(halt) = halted()
            {
                return Err(halt);
            }
            match self.identity.status() {
                ProcessStatus::Created => return Err(KernelError::InvalidState.into()),
                ProcessStatus::Exiting | ProcessStatus::Exited => return Ok(false),
                ProcessStatus::Started => {}
            }
            if let Some(TerminationRequest::LastThread) = request
                && let Some(halt) = halted()
            {
                return Err(halt);
            }
            self.execution_status
                .store(ProcessStatus::Exiting as u8, Ordering::Release);
            self.identity
                .status
                .store(ProcessStatus::Exiting as u8, Ordering::Release);
            self.termination_started.store(true, Ordering::Release);
            self.identity
                .termination_requested
                .store(true, Ordering::Release);
        }
        self.scheduler.wake().with_scheduler(|scheduler| {
            self.identity.signaled.store(true, Ordering::Release);
            scheduler.signal_object(self.identity.as_ref());
        });
        Ok(true)
    }
    pub fn terminate(&self) -> Result<(), ProcessError> {
        self.terminate_with_context(TerminationRequest::Caller, &self.owner_retirement_context())
    }
    pub(crate) fn terminate_with_context(
        &self,
        request: TerminationRequest,
        context: &crate::RetirementContext,
    ) -> Result<(), ProcessError> {
        self.check_hosted_callback_liveness()?;
        if !self.admit_termination(Some(request))? {
            return Ok(());
        }
        let _completion = TerminationCompletion(self);
        if let Err(error) = self.terminate_body(context) {
            return Err(self.halt_failure(error));
        }
        Ok(())
    }
    pub(crate) fn begin_current_process_exit(
        &self,
        current: &Thread,
        after: Option<crate::SvcFault>,
    ) -> SvcOutcome {
        let context = self.owner_retirement_context();
        let admitted = match self.admit_termination(None) {
            Ok(admitted) => admitted,
            Err(error) => return SvcOutcome::Halt(crate::SvcFault::Process(error)),
        };
        let _completion = admitted.then(|| TerminationCompletion(self));
        if admitted && let Err(error) = self.terminate_body(&context) {
            return SvcOutcome::Halt(crate::SvcFault::Process(self.halt_failure(error)));
        }
        self.exit_thread_with_context(current.id, Some(current.identity.clone()), context);
        let Some(fault) = after else {
            return SvcOutcome::Returned(SvcReply::default());
        };
        // Another terminator owns this process's end and reports it; a break
        // selects no halt, as for a break on an exiting process.
        if !admitted {
            return SvcOutcome::Stopped;
        }
        // A break ends the process as a halt, not an exit: the halt is
        // selected before this termination completes, so its completion
        // reports the process's end once, as `Halted`.
        self.halt.select(Arc::new(ProcessHalt::Svc(fault)));
        SvcOutcome::Stopped
    }
    pub(crate) fn begin_self_termination(&self, current: &Thread) -> SvcOutcome {
        loop {
            self.identity.dispose_context();
            let outcome = self.begin_current_process_exit(current, None);
            if !matches!(outcome, SvcOutcome::Returned(_)) {
                return outcome;
            }
            // Retain the existing signed-count termination boundary rather than
            // running almost 2^32 decrements after an already negative count.
            if self.resources.decrement_self_termination_count() <= 0 {
                return SvcOutcome::Returned(SvcReply::default());
            }
        }
    }
    fn terminate_body(&self, context: &crate::RetirementContext) -> Result<(), ProcessError> {
        let current = context.caller().map(|caller| caller.thread.identity.id);
        self.terminate_threads(current, context)?;
        self.destroy_handles(context)?;
        self.close_cpu_persistence();
        if self.accounting.lock().unwrap().ever_started {
            self.resources.release_memory();
        }
        {
            let mut accounting = self.accounting.lock().unwrap();
            accounting.reserved_threads = 0;
            accounting.reserved_memory = 0;
            accounting.tls_slots = 1;
        }
        self.set_status(ProcessStatus::Exited);
        Ok(())
    }
    fn terminate_threads(
        &self,
        current: Option<ThreadId>,
        context: &crate::RetirementContext,
    ) -> Result<(), ProcessError> {
        let slots: Vec<_> = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        {
            let mut scheduler = self.scheduler.lock().unwrap();
            if let Some(current) = current {
                crate::registry::unpin_for_termination(
                    &mut scheduler,
                    self.identity.id,
                    current,
                    context,
                )?;
            }
            for slot in &slots {
                let id = slot.identity.id;
                if Some(id) != current
                    && scheduler
                        .thread(id)
                        .is_ok_and(|thread| thread.status != crate::ThreadStatus::Exited)
                {
                    crate::registry::unpin_for_termination(
                        &mut scheduler,
                        self.identity.id,
                        id,
                        context,
                    )?;
                    scheduler.request_termination_from(id, current)?;
                }
            }
        }
        // A thread whose hosted callback owns it exits only when that callback
        // finishes it. A native terminator (no kernel caller, e.g. hosted
        // shutdown) parks until the exit, as a thread termination waits:
        // thread exits notify the process event and callback returns notify the
        // host watchers. A kernel caller keeps re-entering the scheduler lock,
        // where a pause of its own process can still halt it.
        let native = context.caller().is_none();
        let parker = Arc::new(crate::wake::Parker::default());
        let _exits = self.identity.event.watch(&parker);
        let _returns = self.scheduler.wake().host_watchers().watch(&parker);
        loop {
            let token = parker.token();
            self.check_hosted_callback_liveness()?;
            self.poll_scheduler_fault();
            if let Some(halt) = self.halt() {
                return Err(ProcessError::Termination(halt));
            }
            let slots: Vec<_> = self
                .threads
                .lock()
                .unwrap()
                .values()
                .filter_map(std::sync::Weak::upgrade)
                .collect();
            let slot = {
                let scheduler = self.scheduler.lock().unwrap();
                slots
                    .iter()
                    .find(|slot| {
                        Some(slot.identity.id) != current
                            && scheduler
                                .thread(slot.identity.id)
                                .is_ok_and(|thread| thread.status != crate::ThreadStatus::Exited)
                    })
                    .cloned()
            };
            let Some(slot) = slot else { break };
            let hosted = slot.hosted.load(Ordering::Acquire);
            if hosted {
                let abandoned = {
                    let mut entry = slot.entry.lock().unwrap();
                    if entry.facade != HostFacade::Attached {
                        entry.facade = HostFacade::Abandoned;
                        true
                    } else {
                        false
                    }
                };
                if abandoned {
                    self.exit_thread_with_context(
                        slot.identity.id,
                        Some(slot.identity.clone()),
                        context.clone(),
                    );
                    if let Some(halt) = self.halt() {
                        return Err(ProcessError::Termination(halt));
                    }
                    continue;
                }
            }
            let reference = crate::KernelReference::retain(slot.clone());
            {
                let mut scheduler = self.scheduler.lock().unwrap();
                crate::registry::unpin_for_termination(
                    &mut scheduler,
                    self.identity.id,
                    slot.identity.id,
                    context,
                )?;
                scheduler.request_termination_from(slot.identity.id, current)?;
            }
            reference.release(context)?;
            if hosted && native {
                parker.wait_after(token);
            }
        }
        Ok(())
    }
    fn destroy_handles(&self, context: &crate::RetirementContext) -> Result<(), ProcessError> {
        self.handles.destroy(context).map_err(Into::into)
    }
    fn halt_failure(&self, error: ProcessError) -> ProcessError {
        if let ProcessError::Termination(halt) = error {
            *self.teardown_stopped.lock().unwrap() = true;
            return ProcessError::Termination(self.halt.select(halt));
        }
        if matches!(
            &error,
            ProcessError::HostedCallbackFailed { .. }
                | ProcessError::HostedCallbackReturnedWithoutExit { .. }
        ) {
            *self.teardown_stopped.lock().unwrap() = true;
            return error;
        }
        let halt = Arc::new(match error {
            ProcessError::Scheduler(error) => ProcessHalt::Scheduler(error),
            ProcessError::Retirement(error) => ProcessHalt::Retirement(*error),
            error => ProcessHalt::Svc(crate::SvcFault::Process(error)),
        });
        let halt = self.halt.select(halt);
        *self.teardown_stopped.lock().unwrap() = true;
        ProcessError::Termination(halt)
    }
    pub(super) fn shutdown_kernel(&self) {
        if let Err(error) = self.check_hosted_callback_liveness() {
            self.halt_failure(error);
            self.close_native_cpu();
            return;
        }
        if self.termination_started.load(Ordering::Acquire)
            && !self.termination_complete.is_signaled()
        {
            self.termination_complete.wait();
        }
        if *self.teardown_stopped.lock().unwrap() || self.halt.is_present() {
            self.close_native_cpu();
            return;
        }
        let context = self.owner_retirement_context();
        if let Err(error) = self
            .terminate_threads(None, &context)
            .and_then(|()| self.destroy_handles(&context))
        {
            self.halt_failure(error);
            self.close_native_cpu();
            return;
        }
        self.close_native_cpu();
        if self.accounting.lock().unwrap().ever_started {
            self.resources.release_memory();
        }
        {
            let mut accounting = self.accounting.lock().unwrap();
            accounting.reserved_memory = 0;
            accounting.reserved_threads = 0;
            accounting.tls_slots = 0;
            accounting.heap_capacity = 0;
        }
        self.set_status(ProcessStatus::Exited);
    }
    fn close_native_cpu(&self) {
        self.close_cpu_persistence();
        let engine = self.cpu_owner.lock().unwrap().engine.take();
        if let Some(engine) = engine {
            engine.shutdown();
        }
        self.cpu_owner.lock().unwrap().memory = None;
    }
}
