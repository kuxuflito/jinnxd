use super::*;

impl Process {
    pub(crate) fn check_wait_progress(&self) -> Result<(), ProcessError> {
        self.poll_scheduler_fault();
        if let Some(halt) = self.halt() {
            return Err(ProcessError::Termination(halt));
        }
        if self.execution_stopping() {
            return Err(KernelError::ThreadTerminating.into());
        }
        Ok(())
    }
    pub(crate) fn resume_thread_wait(
        &self,
        current: &Thread,
    ) -> Result<crate::WaitCompletion, ProcessError> {
        self.check_wait_progress()?;
        self.scheduler
            .lock()
            .unwrap()
            .take_completion(current.id)?
            .ok_or_else(|| KernelError::InvalidState.into())
    }
}
