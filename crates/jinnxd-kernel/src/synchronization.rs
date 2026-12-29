use crate::{KernelError, Scheduler, ThreadId, wake::SchedulerWake};
use std::sync::{Arc, Mutex};

/// The synchronization state embedded in each waitable object.
pub struct SourceState {
    wake: SchedulerWake,
    waiters: Mutex<Vec<ThreadId>>,
}
impl SourceState {
    pub(crate) fn new(wake: &SchedulerWake) -> Self {
        Self {
            wake: wake.clone(),
            waiters: Mutex::new(Vec::new()),
        }
    }
    pub(crate) fn wake(&self) -> &SchedulerWake {
        &self.wake
    }
    pub(crate) fn with_waiters(&self, operation: impl FnOnce(&[ThreadId])) {
        operation(&self.waiters.lock().unwrap());
    }
}
/// Readiness is virtual on the existing object owner. The caller retains the
/// kernel transaction while inspecting it or changing its thread waiter list.
pub trait WaitSource: Send + Sync {
    fn source(&self) -> &SourceState;
    fn readiness(&self, _scheduler: &crate::Scheduler) -> bool;
    fn signal(&self, scheduler: &mut Scheduler) {
        assert!(
            scheduler.owns_source(self.source()),
            "foreign synchronization source"
        );
        if self.readiness(scheduler) {
            scheduler.signal_waiters(self.source(), Ok(()));
        }
    }
}
pub type SyncObject = dyn WaitSource;

impl dyn WaitSource {
    /// An actual event for native owners and raw scheduler callers.
    // Callers create a synchronization object and receive its concrete event.
    #[expect(
        clippy::new_ret_no_self,
        reason = "the synchronization-object constructor returns its concrete event owner"
    )]
    pub fn new(wake: &SchedulerWake, signaled: bool) -> Arc<EventState> {
        Arc::new(EventState {
            source: SourceState::new(wake),
            signaled: Mutex::new(signaled),
        })
    }
    pub fn is_signaled_in(&self, scheduler: &Scheduler) -> bool {
        assert!(
            scheduler.owns_source(self.source()),
            "foreign synchronization source"
        );
        self.readiness(scheduler)
    }
    pub fn is_signaled(&self) -> bool {
        self.source()
            .wake
            .with_scheduler(|scheduler| self.is_signaled_in(scheduler))
    }
    pub(crate) fn subscribe_wait(
        self: &Arc<Self>,
        scheduler: &Scheduler,
        thread: ThreadId,
    ) -> SyncSubscription {
        assert!(
            scheduler.owns_source(self.source()),
            "foreign synchronization source"
        );
        self.source().waiters.lock().unwrap().push(thread);
        SyncSubscription {
            source: self.clone(),
            thread,
        }
    }
}

pub(crate) struct SyncSubscription {
    source: Arc<SyncObject>,
    thread: ThreadId,
}
impl Drop for SyncSubscription {
    fn drop(&mut self) {
        let mut waiters = self.source.source().waiters.lock().unwrap();
        if let Some(index) = waiters.iter().position(|thread| *thread == self.thread) {
            waiters.remove(index);
        }
    }
}
pub struct EventState {
    source: SourceState,
    signaled: Mutex<bool>,
}
impl EventState {
    pub(crate) fn wake(&self) -> &SchedulerWake {
        self.source.wake()
    }
    pub fn is_signaled(&self) -> bool {
        (self as &SyncObject).is_signaled()
    }
    pub fn is_signaled_in(&self, scheduler: &Scheduler) -> bool {
        (self as &SyncObject).is_signaled_in(scheduler)
    }
    pub fn clear_in(&self, scheduler: &Scheduler) {
        assert!(
            scheduler.owns_source(&self.source),
            "foreign synchronization source"
        );
        *self.signaled.lock().unwrap() = false;
    }
    pub fn clear(&self) {
        self.wake()
            .with_scheduler(|scheduler| self.clear_in(scheduler));
    }
    pub fn clear_if_signaled(&self) -> Result<(), KernelError> {
        self.wake().with_scheduler(|_| {
            let mut signaled = self.signaled.lock().unwrap();
            if !*signaled {
                return Err(KernelError::InvalidState);
            }
            *signaled = false;
            Ok(())
        })
    }
    pub fn set_signaled(&self, signaled: bool) {
        self.wake().with_scheduler(|scheduler| {
            if signaled {
                self.signal(scheduler);
            } else {
                self.clear_in(scheduler);
            }
        });
    }
}
impl WaitSource for EventState {
    fn source(&self) -> &SourceState {
        &self.source
    }
    fn readiness(&self, _scheduler: &crate::Scheduler) -> bool {
        *self.signaled.lock().unwrap()
    }
    fn signal(&self, scheduler: &mut Scheduler) {
        assert!(
            scheduler.owns_source(&self.source),
            "foreign synchronization source"
        );
        let mut signaled = self.signaled.lock().unwrap();
        if !*signaled {
            *signaled = true;
            drop(signaled);
            scheduler.signal_waiters(&self.source, Ok(()));
        }
    }
}
/// Both endpoints retain the same actual event and its embedded waiter list.
#[derive(Clone)]
pub struct ReadableEvent(pub(crate) Arc<EventState>);
#[derive(Clone)]
pub struct WritableEvent(pub(crate) Arc<EventState>);
pub fn event_pair(wake: &SchedulerWake) -> (ReadableEvent, WritableEvent) {
    let state = Arc::new(EventState {
        source: SourceState::new(wake),
        signaled: Mutex::new(false),
    });
    (ReadableEvent(state.clone()), WritableEvent(state))
}
impl ReadableEvent {
    pub fn wait_source(&self) -> Arc<SyncObject> {
        self.0.clone()
    }
    pub fn is_signaled(&self) -> bool {
        (&*self.0 as &SyncObject).is_signaled()
    }
    pub fn clear_in(&self, scheduler: &Scheduler) {
        self.0.clear_in(scheduler);
    }
    pub fn clear(&self) {
        self.0.clear();
    }
    pub fn clear_if_signaled(&self) -> Result<(), KernelError> {
        self.0.clear_if_signaled()
    }
}
impl WritableEvent {
    pub(crate) fn signal_in(&self, scheduler: &mut Scheduler) {
        self.0.signal(scheduler);
    }
    pub fn signal(&self) {
        self.0.set_signaled(true);
    }
    pub fn clear(&self) {
        self.0.clear();
    }
}

/// KConditionVariable's withholder list. Membership changes only inside the
/// owning scheduler transaction; its mutex provides Rust interior mutability.
#[derive(Default)]
pub(crate) struct ThreadConditionList(Mutex<Vec<ThreadId>>);
impl ThreadConditionList {
    pub(crate) fn insert(&self, id: ThreadId) {
        self.0.lock().unwrap().push(id);
    }
    pub(crate) fn remove(&self, id: ThreadId) {
        self.0.lock().unwrap().retain(|thread| *thread != id);
    }
    pub(crate) fn take(&self) -> Vec<ThreadId> {
        std::mem::take(&mut *self.0.lock().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn event_signal_survives_writable_close_and_clears_once() {
        let kernel = crate::SchedulerLock::new(crate::Scheduler::new(
            crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
        ));
        let (readable, writable) = event_pair(kernel.wake());
        let retained = readable.wait_source();
        assert!(!readable.is_signaled());
        assert_eq!(readable.clear_if_signaled(), Err(KernelError::InvalidState));
        writable.signal();
        drop(writable);
        assert!(retained.is_signaled());
        assert_eq!(readable.clear_if_signaled(), Ok(()));
        assert!(!retained.is_signaled());
        readable.clear();
        assert_eq!(readable.clear_if_signaled(), Err(KernelError::InvalidState));
    }

    #[test]
    fn concurrent_reset_has_one_success_and_signal_is_visible() {
        let kernel = crate::SchedulerLock::new(crate::Scheduler::new(
            crate::GuestPlatform::for_target(jinnxd_content::GuestTarget::Nx1),
        ));
        let source = SyncObject::new(kernel.wake(), false);
        let publish = source.clone();
        std::thread::spawn(move || publish.set_signaled(true))
            .join()
            .unwrap();
        let barrier = Arc::new(std::sync::Barrier::new(3));
        let workers: Vec<_> = (0..2)
            .map(|_| {
                let source = source.clone();
                let barrier = barrier.clone();
                std::thread::spawn(move || {
                    barrier.wait();
                    source.clear_if_signaled()
                })
            })
            .collect();
        barrier.wait();
        let successes = workers
            .into_iter()
            .map(|worker| worker.join().unwrap())
            .filter(Result::is_ok)
            .count();
        assert_eq!(successes, 1);
        assert!(!source.is_signaled());
    }
}
