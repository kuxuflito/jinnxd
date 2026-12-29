//! Waits of a guest thread inside a host function (`jinnxd_cpu::guest::HostFunctions`), with
//! the kernel's waiting primitive: the thread is waiting in the scheduler's view, so it can be
//! paused, suspended, cancelled and terminated while it waits, as in `WaitSynchronization`.
use super::*;

/// How a host function's wait ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostWait {
    Signaled,
    TimedOut,
    /// The wait was cancelled or the thread is terminating. The host function must not complete
    /// its operation; the thread's next poll ends it.
    Interrupted,
}

/// Waits the calling guest thread until `event` is signaled or `timeout` nanoseconds pass, as
/// `WaitSynchronization` does: a negative timeout waits without end. A pause or suspension
/// during the wait holds the thread after the event is signaled until it is resumed. Only a
/// guest thread inside a host function may call this, and it must hold no borrow of its own
/// architectural state, which a debugger can read while it waits.
pub fn wait_in_host_function(
    event: &crate::ReadableEvent,
    timeout: i64,
) -> Result<HostWait, ProcessError> {
    let current = current::current().ok_or(KernelError::InvalidState)?;
    let process = &current.process;
    let thread = &current.slot.thread;
    let wait = process.scheduler.lock().unwrap().wait_any(
        thread.id,
        vec![event.wait_source()],
        timeout,
        &|| process.now_ns(),
    );
    let completion = match wait {
        Ok(crate::WaitStart::Ready(completion)) => completion,
        Ok(crate::WaitStart::Pending) => match process.resume_thread_wait(thread) {
            Ok(completion) => completion,
            Err(ProcessError::Kernel(error)) if interrupts(error) => {
                return Ok(HostWait::Interrupted);
            }
            Err(error) => return Err(error),
        },
        Err(crate::SchedulerError::Kernel(error)) if interrupts(error) => {
            return Ok(HostWait::Interrupted);
        }
        Err(error) => return Err(error.into()),
    };
    match completion.result {
        Ok(()) => Ok(HostWait::Signaled),
        Err(KernelError::TimedOut) => Ok(HostWait::TimedOut),
        Err(error) if interrupts(error) => Ok(HostWait::Interrupted),
        Err(error) => Err(ProcessError::Kernel(error)),
    }
}

/// Whether a wait error ends the wait for the call to run again: a cancellation, or the thread
/// terminating. Any other error is the wait's failure.
pub(super) fn interrupts(error: KernelError) -> bool {
    matches!(
        error,
        KernelError::Cancelled | KernelError::ThreadTerminating
    )
}
