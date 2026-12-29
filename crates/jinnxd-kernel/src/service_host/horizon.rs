use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ManagedSelection {
    Stop,
    Notify,
}

#[derive(Default)]
pub(super) struct HorizonWait {
    pub(super) stop: bool,
    notify: bool,
    linked: bool,
    pub(super) selected: Option<ManagedSelection>,
    caller: Option<(ThreadId, crate::SchedulerWake)>,
}
impl HorizonWait {
    pub(super) fn signal(&mut self, selection: ManagedSelection) {
        match selection {
            ManagedSelection::Stop => self.stop = true,
            ManagedSelection::Notify => self.notify = true,
        }
        if self.linked && self.selected.is_none() {
            self.selected = Some(selection);
            if let Some((id, wake)) = &self.caller {
                // MultiWait records the holder before cancelling. The kernel
                // latch also covers cancellation before wait admission.
                wake.cancel_synchronization(*id);
            }
        }
    }
    pub(super) fn link(&mut self, thread: &crate::HostedThread) -> Option<ManagedSelection> {
        self.caller = Some((
            ThreadId(thread.ipc_context().thread_id),
            thread.wake_handle(),
        ));
        self.selected = None;
        self.linked = true;
        self.selected = if self.stop {
            Some(ManagedSelection::Stop)
        } else if self.notify {
            Some(ManagedSelection::Notify)
        } else {
            None
        };
        self.selected
    }
    pub(super) fn unlink(&mut self) {
        self.linked = false;
        self.caller = None;
    }
}

impl HostedServer {
    pub fn request_stop_processing(&self) {
        self.horizon_wait
            .lock()
            .unwrap()
            .signal(ManagedSelection::Stop);
    }
    pub fn resume_processing(&self) {
        // Clearing the event does not revoke a holder already selected by a wait.
        self.horizon_wait.lock().unwrap().stop = false;
    }
    pub(super) fn notify_horizon(&self) {
        self.horizon_wait
            .lock()
            .unwrap()
            .signal(ManagedSelection::Notify);
    }

    /// Runs the SDK ServerManager request loop. Its caller owns managed server
    /// disposal, SM client disposal and the hosted thread's normal callback tail.
    pub fn run_horizon(&self, thread: &mut crate::HostedThread) -> Result<(), HostedRunError> {
        if self.profile() != ServiceProfile::Horizon {
            return Err(kernel_fault(KernelError::InvalidCombination).into());
        }
        let result = self.horizon_requests(thread);
        match result {
            Ok(()) | Err(HostedRunError::Thread(crate::HostedThreadError::Terminated)) => {}
            Err(HostedRunError::Thread(crate::HostedThreadError::Kernel(
                KernelError::ThreadTerminating,
            ))) => {}
            Err(error) => return Err(error),
        }
        // The request loop unlinks sessions only on normal loop exit. Ports stay
        // linked until the caller disposes each server.
        let mut state = self.state.lock().unwrap();
        let sessions = state.session_order.clone();
        state.wait_order.retain(|handle| !sessions.contains(handle));
        Ok(())
    }

    fn horizon_requests(&self, thread: &mut crate::HostedThread) -> Result<(), HostedRunError> {
        loop {
            let handles = self.state.lock().unwrap().wait_order.clone();
            let mut selected = self.horizon_wait.lock().unwrap().link(thread);
            let handle = loop {
                if let Some(selection) = selected {
                    let mut wait = self.horizon_wait.lock().unwrap();
                    wait.unlink();
                    match selection {
                        ManagedSelection::Stop => return Ok(()),
                        ManagedSelection::Notify => {
                            wait.notify = false;
                            break None;
                        }
                    }
                }
                let reply = thread.wait_handles(&handles, -1)?;
                if reply.result as u32 == KernelError::Cancelled.result_code() {
                    selected = self.horizon_wait.lock().unwrap().selected;
                    continue;
                }
                if reply.result != 0 {
                    // AbortOnFailure faults here; holders remain linked because
                    // the wait has no fault cleanup.
                    if reply.result as u32 == KernelError::ThreadTerminating.result_code() {
                        return Err(crate::HostedThreadError::Kernel(
                            KernelError::ThreadTerminating,
                        )
                        .into());
                    }
                    return Err(ServiceFault::Host(reply.result as u32).into());
                }
                let index = reply.outputs[0] as i32;
                let selected_handle = (index >= 0)
                    .then(|| handles.get(index as usize).copied())
                    .flatten()
                    .ok_or(HostedRunError::InvalidSelection(index))?;
                // Only a kernel success after admission overrides a managed
                // selection. Initially signalled events never enter the syscall.
                self.horizon_wait.lock().unwrap().unlink();
                break Some(selected_handle);
            };
            let Some(handle) = handle else { continue };
            let outcome = self.process_horizon_ready(thread, handle)?;
            if let HostedOutcome::Fault(fault) = outcome {
                return Err(HostedRunError::Dispatch(fault));
            }
            // An ordinary failed result from processing a request is not checked.
            if !thread.running() {
                return Ok(());
            }
        }
    }

    pub(super) fn process_horizon_ready(
        &self,
        thread: &mut crate::HostedThread,
        handle: u32,
    ) -> Result<HostedOutcome, HostedRunError> {
        if self.state.lock().unwrap().ports.contains_key(&handle) {
            return self.process_ready(handle).map_err(Into::into);
        }
        let _worker = self.worker.lock().unwrap();
        let session = {
            let mut state = self.state.lock().unwrap();
            state.wait_order.retain(|entry| *entry != handle);
            state
                .sessions
                .get(&handle)
                .cloned()
                .ok_or_else(|| kernel_fault(KernelError::InvalidHandle))?
        };
        let endpoint = session
            .endpoint
            .lock()
            .unwrap()
            .clone()
            .ok_or_else(|| kernel_fault(KernelError::InvalidHandle))?;
        let pointer = session.borrow_service().pointer_buffer;
        loop {
            self.reset_receive(pointer).map_err(kernel_fault)?;
            // Receiving uses ReplyAndReceive, which retries NotFound within
            // the actual wait/receive operation and retains suspended IPC phases.
            let reply = thread.reply_and_receive_handles(&[handle], 0, -1)?;
            let result = reply.result as u32;
            if result == KernelError::ReceiveListBroken.result_code() {
                continue;
            }
            if result == KernelError::PortRemoteClosed.result_code() {
                self.close_session(handle)?;
                return Ok(HostedOutcome::RemoteClosed);
            }
            if result != 0 {
                return Ok(HostedOutcome::Rejected(result));
            }
            break;
        }
        self.dispatch_received(handle, session, endpoint, pointer, false)
            .map_err(Into::into)
    }
}
