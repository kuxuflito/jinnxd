//! Guest arbitration mutexes acquired by host functions, using the calling guest thread's
//! owner tag and the scheduler's priority inheritance and ownership handoff.
use super::*;
use crate::arbitration::{LISTENERS, UserMutex};

/// Runs `operation` while owning the guest arbitration word at `address` as `tag`.
/// The tag must be a thread handle naming the calling guest thread, without the waiter bit.
/// Contention waits in the scheduler; cancellation follows ArbitrateLock semantics. A pause
/// holds the thread until it resumes. An interrupted acquisition returns `None` without
/// running the operation, so the host call can restart before producing side effects.
/// An operation returning an error as its value also releases the mutex. The operation must
/// hold no architectural-state borrow across a kernel wait and must not recursively acquire
/// this nonrecursive mutex.
pub fn with_user_mutex_in_host_function<T>(
    address: u64,
    tag: u32,
    operation: impl FnOnce() -> T,
) -> Result<Option<T>, ProcessError> {
    let Some(current) = lock(address, tag)? else {
        return Ok(None);
    };
    let result = operation();
    unlock(&current.process, current.slot.thread.id, address, tag)?;
    Ok(Some(result))
}

fn lock(
    address: u64,
    tag: u32,
) -> Result<Option<std::rc::Rc<current::CurrentThread>>, ProcessError> {
    let current = current::current().ok_or(KernelError::InvalidState)?;
    let process = &current.process;
    let thread = &current.slot.thread;
    if tag == 0 || tag & LISTENERS != 0 || !address.is_multiple_of(4) {
        return Err(KernelError::InvalidState.into());
    }
    if process.thread_identity(tag, thread)?.id != thread.id {
        return Err(KernelError::InvalidHandle.into());
    }
    let memory = &process.resources.memory;
    loop {
        let observed = memory.compare_exchange(address, 4, 0, u128::from(tag))? as u32;
        if observed == 0 {
            break;
        }
        // Retry only a changed CAS value. An owned word always enters kernel arbitration,
        // which parks this continuation instead of polling the owner's progress.
        if observed & LISTENERS == 0
            && memory.compare_exchange(
                address,
                4,
                u128::from(observed),
                u128::from(observed | LISTENERS),
            )? as u32
                != observed
        {
            continue;
        }
        let owner_tag = observed & !LISTENERS;
        let owner = process
            .handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(owner_tag)
            .map(|owner| owner.identity.id);
        let waiting = process.scheduler.lock().unwrap().arbitrate_lock(
            thread.id,
            owner,
            owner_tag,
            UserMutex {
                address,
                handle: tag,
            },
            memory,
            &|| process.now_ns(),
        );
        let waiting = match waiting {
            Ok(waiting) => waiting,
            Err(crate::SchedulerError::Kernel(error)) if super::host_wait::interrupts(error) => {
                return Ok(None);
            }
            Err(error) => return Err(error.into()),
        };
        if !waiting {
            continue;
        }
        let completion = process
            .resume_thread_wait(thread)
            .and_then(|completion| completion.result.map_err(ProcessError::from));
        if let Err(error) = completion {
            // Termination can arrive after the kernel handed this thread ownership but
            // before its continuation resumed. Release that handoff without running user work.
            if memory.atomic_read(address, 4)? as u32 & !LISTENERS == tag {
                unlock(process, thread.id, address, tag)?;
            }
            return match error {
                ProcessError::Kernel(error) if super::host_wait::interrupts(error) => Ok(None),
                error => Err(error),
            };
        }
        if memory.atomic_read(address, 4)? as u32 & !LISTENERS == tag {
            break;
        }
    }
    Ok(Some(current))
}

fn unlock(process: &Process, thread: ThreadId, address: u64, tag: u32) -> Result<(), ProcessError> {
    let observed = process
        .resources
        .memory
        .compare_exchange(address, 4, u128::from(tag), 0)? as u32;
    if observed == tag {
        return Ok(());
    }
    if observed != (tag | LISTENERS) {
        return Err(KernelError::InvalidState.into());
    }
    process.scheduler.lock().unwrap().arbitrate_unlock(
        thread,
        address,
        &process.resources.memory,
    )?;
    Ok(())
}
