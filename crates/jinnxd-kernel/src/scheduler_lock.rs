//! The scheduler critical section. Every transaction mutates kernel state
//! directly; its release selects threads once, unlocks and wakes exactly the
//! cores and threads the transaction changed.

mod handoff;

use crate::{scheduler::Scheduler, wake::SchedulerWake};
use std::{
    cell::Cell,
    ops::{Deref, DerefMut},
    sync::{Arc, LockResult, Mutex, MutexGuard, PoisonError},
};

thread_local! {
    /// The scheduler transaction held by this native thread.
    static HELD: Cell<usize> = const { Cell::new(0) };
}

pub struct SchedulerLock {
    scheduler: Mutex<Scheduler>,
    wake: SchedulerWake,
    /// The scheduler's immutable platform, readable without the lock.
    platform: crate::GuestPlatform,
    cores: Box<[Arc<crate::scheduler::CoreState>]>,
    idle: Box<[Mutex<handoff::IdleState>]>,
}

impl SchedulerLock {
    pub(crate) fn new(scheduler: Scheduler) -> Arc<Self> {
        Arc::new_cyclic(|this| {
            let wake = scheduler.wake_handle();
            wake.bind(this.clone());
            let platform = scheduler.platform;
            Self {
                platform,
                cores: scheduler.cores.clone(),
                scheduler: Mutex::new(scheduler),
                wake,
                idle: (0..platform.core_count())
                    .map(|_| {
                        Mutex::new(handoff::IdleState {
                            active: true,
                            signalled: true,
                        })
                    })
                    .collect(),
            }
        })
    }

    pub(crate) fn platform(&self) -> crate::GuestPlatform {
        self.platform
    }

    pub fn lock(&self) -> LockResult<SchedulerGuard<'_>> {
        match self.scheduler.lock() {
            Ok(guard) => Ok(self.enter(guard)),
            Err(error) => Err(PoisonError::new(self.enter(error.into_inner()))),
        }
    }

    pub(crate) fn resume_hosted_body(&self, context: &crate::thread::SchedulingContext) {
        let _scheduler = self
            .scheduler
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        context.resume();
    }

    pub(crate) fn halt_hosted_body(&self, context: &crate::thread::SchedulingContext) {
        let _scheduler = self
            .scheduler
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        context.halt();
    }

    fn enter<'a>(&'a self, guard: MutexGuard<'a, Scheduler>) -> SchedulerGuard<'a> {
        let previous = HELD.replace(self.address());
        SchedulerGuard {
            lock: self,
            guard: Some(guard),
            previous,
        }
    }

    pub fn wake_handle(&self) -> SchedulerWake {
        self.wake.clone()
    }

    /// The scheduler's wake handle, without taking the lock.
    pub(crate) fn wake(&self) -> &SchedulerWake {
        &self.wake
    }

    pub(crate) fn held_by_current_thread(&self) -> bool {
        HELD.get() == self.address()
    }

    fn address(&self) -> usize {
        self as *const Self as usize
    }
}

pub struct SchedulerGuard<'a> {
    lock: &'a SchedulerLock,
    guard: Option<MutexGuard<'a, Scheduler>>,
    previous: usize,
}

impl Deref for SchedulerGuard<'_> {
    type Target = Scheduler;
    fn deref(&self) -> &Scheduler {
        self.guard.as_ref().unwrap()
    }
}

impl DerefMut for SchedulerGuard<'_> {
    fn deref_mut(&mut self) -> &mut Scheduler {
        self.guard.as_mut().unwrap()
    }
}

impl Drop for SchedulerGuard<'_> {
    /// Leaves the critical section: selects threads inside the lock, then
    /// reschedules the changed cores after unlocking.
    fn drop(&mut self) {
        let mut guard = self.guard.take().unwrap();
        let (scheduled_cores, rearm) = if std::thread::panicking() {
            (0, None)
        } else {
            (guard.select_threads(), guard.take_preemption_rearm())
        };
        let outbox = guard.take_outbox();
        HELD.set(self.previous);
        drop(guard);
        if !outbox.is_empty() {
            self.lock.wake.deliver_outbox(outbox);
        }
        if let Some(now) = rearm {
            self.lock.wake.rearm_after_release(now);
        }
        self.lock.enable_scheduling(scheduled_cores);
    }
}
