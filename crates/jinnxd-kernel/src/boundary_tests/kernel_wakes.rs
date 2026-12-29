//! Event signaling preserves independent thread progress after a scheduler fault.
use crate::{KernelError, Scheduler, SchedulerLock, ThreadId, WaitStart, event_pair};
use jinnxd_cpu::dispatch::lifecycle::ExecutionControl;
use std::sync::Arc;

/// A failed waiter enqueue leaves an unrelated event able to resume its thread.
#[test]
fn failed_waiter_enqueue_does_not_block_an_unrelated_event() {
    let lock = SchedulerLock::new(Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    )));
    let (faulting_event, faulting_signal) = event_pair(&lock.wake_handle());
    let (other_event, other_signal) = event_pair(&lock.wake_handle());
    let (faulting, other) = (ThreadId(1), ThreadId(2));
    {
        let mut scheduler = lock.lock().unwrap();
        for (id, core) in [(faulting, 0), (other, 1)] {
            scheduler
                .register(id, 0x51, 20, core, Arc::new(ExecutionControl::default()))
                .unwrap();
            scheduler.start(id).unwrap();
        }
        for (id, event) in [(faulting, &faulting_event), (other, &other_event)] {
            assert_eq!(
                scheduler
                    .wait_any(id, vec![event.wait_source()], -1, &|| 0)
                    .unwrap(),
                WaitStart::Pending
            );
        }
        // Stored while the thread is out of the queues; it faults when the
        // completed wait re-enqueues it.
        scheduler.set_priority(faulting, -7, None).unwrap();
    }
    let faulting_joined = std::thread::spawn(move || faulting_signal.signal()).join();
    let other_joined = std::thread::spawn(move || other_signal.signal()).join();
    faulting_joined.unwrap();
    other_joined.unwrap();
    {
        let mut scheduler = lock.lock().unwrap();
        assert_eq!(scheduler.selected(1), Some(other));
        let completion = scheduler.take_completion(other).unwrap().unwrap();
        assert_eq!(completion.result, Ok(()));
        assert_eq!(completion.index, 0);
    }
    assert_eq!(
        lock.lock().unwrap().poll(),
        Err(crate::SchedulerError::PriorityIndex(-7))
    );
}

/// Signalling an event wakes its waiters inside the same critical section. A thread that has seen
/// the event signalled (ResetSignal succeeded) and then cancels the waiter therefore finds it
/// already woken with Success, and the cancel latches for the waiter's next wait.
#[test]
fn cancel_after_observed_signal_returns_success_and_latches() {
    let lock = SchedulerLock::new(Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    )));
    let (readable, writable) = event_pair(&lock.wake_handle());
    let waiter = ThreadId(1);
    {
        let mut scheduler = lock.lock().unwrap();
        scheduler
            .register(waiter, 0x51, 20, 0, Arc::new(ExecutionControl::default()))
            .unwrap();
        scheduler.start(waiter).unwrap();
        assert_eq!(
            scheduler
                .wait_any(waiter, vec![readable.wait_source()], -1, &|| 0)
                .unwrap(),
            WaitStart::Pending
        );
    }
    writable.signal();
    // Observer: ResetSignal succeeds, then CancelSynchronization, which the SVC
    // performs directly under the scheduler lock (svc/sync.rs).
    assert_eq!(readable.clear_if_signaled(), Ok(()));
    lock.lock().unwrap().cancel_synchronization(waiter).unwrap();
    let mut scheduler = lock.lock().unwrap();
    let completion = scheduler.take_completion(waiter).unwrap().unwrap();
    assert_eq!(completion.result, Ok(()));
    assert_eq!(completion.index, 0);
    let next = scheduler
        .wait_any(waiter, vec![readable.wait_source()], -1, &|| 0)
        .unwrap();
    assert!(
        matches!(next, WaitStart::Ready(completion) if completion.result == Err(KernelError::Cancelled)),
        "the cancel did not latch for the next wait: {next:?}"
    );
}
