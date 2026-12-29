use std::sync::atomic::Ordering;

use super::Scheduler;

// Test resets must retain the wake already bound to the scheduler lock.
pub(crate) fn reset_manual_scheduler(lock: &crate::SchedulerLock) {
    let replaced = {
        let mut scheduler = lock.lock().unwrap();
        scheduler.wake.stop_preemption();
        for core in &scheduler.cores {
            *core.owner.lock().unwrap() = Default::default();
            core.needs_scheduling.store(false, Ordering::Release);
        }
        let manual = Scheduler {
            cores: scheduler.cores.clone(),
            wake: scheduler.wake_handle(),
            ..Scheduler::new(scheduler.platform)
        };
        std::mem::replace(&mut *scheduler, manual)
    };
    // Dropping the replaced timer driver joins its worker, which may be
    // waiting for the scheduler lock to expire a deadline.
    drop(replaced);
}
