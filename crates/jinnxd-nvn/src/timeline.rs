//! Fence values: one timeline per driver. `nvnQueueFenceSync` takes the next value, the executor
//! creates a renderer sync point for it after that queue's earlier commands, and the value
//! completes when the GPU passes that point. Queues may complete out of issue order; the
//! completion sequence serves resource retirement. Waiting threads wait in the kernel.
use jinnxd_gpu::HostDriverError;
use jinnxd_kernel::{HostWait, SchedulerWake, WritableEvent, event_pair, wait_in_host_function};
use std::sync::{
    Arc, Mutex, PoisonError,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

/// The newest completion the completion worker retired: the GPU passed its sync, so the
/// resources its work used are free and its writes are in process memory.
#[derive(Default)]
pub(crate) struct Retired {
    sequence: AtomicU64,
}
impl Retired {
    pub(crate) fn get(&self) -> u64 {
        self.sequence.load(Ordering::Acquire)
    }
    /// Publishes completion `sequence` as retired.
    pub(crate) fn retire(&self, sequence: u64) {
        self.sequence.store(sequence, Ordering::Release);
    }
    /// A guard for the completion worker: if the worker unwinds, it fails `timeline`, which
    /// wakes the executor, so that no thread waits for a completion the worker can no longer
    /// retire.
    pub(crate) fn unwind_guard(timeline: &Timeline) -> WorkerUnwindGuard<'_> {
        WorkerUnwindGuard { timeline }
    }
}
/// Fails the timeline and wakes the executor when dropped during the completion worker's
/// unwinding.
pub(crate) struct WorkerUnwindGuard<'a> {
    timeline: &'a Timeline,
}
impl Drop for WorkerUnwindGuard<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.timeline
                .fail(u64::MAX, Box::new(CompletionWorkerPanicked));
        }
    }
}
/// The completion worker panicked, so no later completion retires.
#[derive(Debug)]
struct CompletionWorkerPanicked;
impl std::fmt::Display for CompletionWorkerPanicked {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("the completion worker panicked")
    }
}
impl std::error::Error for CompletionWorkerPanicked {}

pub(crate) struct Timeline {
    issued: AtomicU64,
    next: AtomicU64,
    free: super::executor::transport::Transport<usize>,
    slots: Box<[Arc<Stamp>]>,
    failed: AtomicBool,
    waiters: Mutex<Waiters>,
    wake: SchedulerWake,
    executor_wake: Box<dyn Fn() + Send + Sync>,
    /// Whether work or a completion arrived since the executor last looked for work.
    arrived: AtomicBool,
}
#[derive(Default)]
struct Waiters {
    /// Each waiting thread's token, value and event.
    list: Vec<(u64, u64, WritableEvent)>,
    next_token: u64,
    failure: Option<FenceFailure>,
}

/// A fence slot and the value a submitted wait observes in that slot.
#[derive(Clone)]
pub(crate) struct Dependency {
    slot: Arc<Stamp>,
    value: u64,
}
struct Stamp {
    value: AtomicU64,
    completed: AtomicU64,
    executed: AtomicU64,
    /// Whether any guest thread has polled or waited on this slot's current fence value.
    waited: AtomicBool,
}
impl Dependency {
    pub(crate) fn reached(&self) -> bool {
        self.slot.value.load(Ordering::Acquire) != self.value
            || self.slot.completed.load(Ordering::Acquire) >= self.value
    }
    pub(crate) fn executed(&self) -> bool {
        self.reached() || self.slot.executed.load(Ordering::Acquire) >= self.value
    }
    pub(crate) fn mark_executed(&self) {
        self.slot.executed.store(self.value, Ordering::Release);
    }
}

/// A completion that cannot publish its value because its GPU wait failed.
/// The original typed cause is shared by the completion worker, CPU waiters and executor.
#[derive(Clone, Debug)]
pub(crate) struct FenceFailure {
    value: u64,
    cause: Arc<dyn std::error::Error + Send + Sync>,
}
impl std::fmt::Display for FenceFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "fence {} failed: {}", self.value, self.cause)
    }
}
impl std::error::Error for FenceFailure {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(self.cause.as_ref())
    }
}

/// How a wait for a fence value ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reached {
    /// The value had completed when the wait began.
    Already,
    Now,
    TimedOut,
    /// The kernel ended the wait: the call must restart.
    Interrupted,
}

/// Concurrently incomplete fences supported by the preprovisioned timeline slots.
pub(crate) const FENCE_SLOTS: usize = 4096;
/// A value of serial zero, which no fence takes: it has always been reached.
pub(crate) const REACHED: u64 = 1;

impl Timeline {
    pub(crate) fn new(
        wake: SchedulerWake,
        executor_wake: impl Fn() + Send + Sync + 'static,
    ) -> Self {
        let free = super::executor::transport::Transport::new(FENCE_SLOTS);
        for index in 0..FENCE_SLOTS {
            assert!(free.push(index).is_ok());
        }
        Self {
            free,
            next: AtomicU64::new(0),
            issued: AtomicU64::new(0),
            slots: (0..FENCE_SLOTS)
                .map(|_| {
                    Arc::new(Stamp {
                        value: AtomicU64::new(0),
                        completed: AtomicU64::new(0),
                        executed: AtomicU64::new(0),
                        waited: AtomicBool::new(false),
                    })
                })
                .collect(),
            failed: AtomicBool::new(false),
            waiters: Mutex::default(),
            wake,
            executor_wake: Box::new(executor_wake),
            arrived: AtomicBool::new(false),
        }
    }
    /// Whether any guest thread has polled or waited on the incomplete fence `value`.
    pub(crate) fn is_waited(&self, value: u64) -> bool {
        self.slot(value)
            .is_some_and(|slot| slot.waited.load(Ordering::Acquire))
    }
    pub(crate) fn reached(&self, value: u64) -> bool {
        value < FENCE_SLOTS as u64
            || (self.issued(value)
                && self
                    .slot(value)
                    .is_none_or(|slot| slot.completed.load(Ordering::Acquire) >= value))
    }

    fn slot(&self, value: u64) -> Option<&Arc<Stamp>> {
        let slot = &self.slots[value as usize % FENCE_SLOTS];
        (slot.value.load(Ordering::Acquire) == value).then_some(slot)
    }
    /// Takes a free slot without allocation, search or a lock, for a fence of the guest entry
    /// `entry`.
    pub(crate) fn reserve(
        &self,
        entry: &'static str,
    ) -> Result<(u64, Dependency), HostDriverError> {
        let index = self.free.pop().ok_or_else(|| fence_capacity(entry))?;
        let serial = self.next.fetch_add(1, Ordering::Relaxed) + 1;
        let value = serial * FENCE_SLOTS as u64 + index as u64;
        let slot = &self.slots[index];
        slot.waited.store(false, Ordering::Release);
        slot.value.store(value, Ordering::Release);
        self.issued.fetch_max(value, Ordering::Release);
        Ok((
            value,
            Dependency {
                slot: slot.clone(),
                value,
            },
        ))
    }
    /// Returns a reserved fence that no submitted work can execute.
    pub(crate) fn cancel(&self, value: u64) {
        let index = value as usize % FENCE_SLOTS;
        self.slots[index].completed.store(value, Ordering::Release);
        assert!(self.free.push(index).is_ok());
    }
    pub(crate) fn failed_issue(&self) -> Option<u64> {
        self.failed
            .load(Ordering::Acquire)
            .then(|| self.issued.load(Ordering::Acquire))
    }
    pub(crate) fn issued(&self, value: u64) -> bool {
        value <= self.issued.load(Ordering::Acquire)
    }
    pub(crate) fn dependency(&self, value: u64) -> Option<Dependency> {
        if self.reached(value) {
            None
        } else {
            self.slot(value).map(|slot| Dependency {
                slot: slot.clone(),
                value,
            })
        }
    }
    /// Completes `values` without completing an earlier parked queue's values. The caller wakes
    /// the executor once for the values it completes together.
    pub(crate) fn complete(&self, values: &[u64]) {
        if values.is_empty() {
            return;
        }
        // A poisoned lock holds consistent waiters; see `fail`.
        let mut waiters = self.waiters.lock().unwrap_or_else(PoisonError::into_inner);
        if waiters.failure.is_some() {
            return;
        }
        for &value in values {
            let slot = self.slot(value).expect("a completion has a reserved slot");
            slot.completed.store(value, Ordering::Release);
            assert!(self.free.push(value as usize % FENCE_SLOTS).is_ok());
        }
        waiters.list.retain(|(_, waited, event)| {
            let done = self.reached(*waited);
            if done {
                event.signal();
            }
            !done
        });
    }
    pub(crate) fn wake_executor(&self) {
        self.work_arrived();
        (self.executor_wake)();
    }
    /// Notes, after work was published or made runnable, that the executor has work to look
    /// for.
    pub(crate) fn work_arrived(&self) {
        self.arrived.store(true, Ordering::Release);
    }
    /// Clears the note before the executor takes its work. The swap reads the latest note, so
    /// work published before it is visible to the take that follows, and work published after
    /// it sets the note again.
    pub(crate) fn look_for_work(&self) {
        self.arrived.swap(false, Ordering::AcqRel);
    }
    /// Whether work or a completion arrived since the executor last looked for work.
    pub(crate) fn has_arrived(&self) -> bool {
        self.arrived.load(Ordering::Acquire)
    }
    /// Retains the first failed completion and wakes waiters without publishing its writes.
    pub(crate) fn fail(&self, value: u64, cause: HostDriverError) {
        // A panic while the lock is held, in `complete`'s slot lookup or free-list push,
        // happens before `list` or `failure` change, so a poisoned lock holds consistent
        // waiters. Clearing the poison lets later `failure` and wait calls read the failure
        // stored here.
        let mut waiters = self.waiters.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiters.clear_poison();
        if waiters.failure.is_none() {
            waiters.failure = Some(FenceFailure {
                value,
                cause: cause.into(),
            });
        }
        self.failed.store(true, Ordering::Release);
        let waiting = std::mem::take(&mut waiters.list);
        drop(waiters);
        self.wake_executor();
        for (_, _, event) in waiting {
            event.signal();
        }
    }
    /// The terminal completion failure, which prevents the executor from accepting more work.
    pub(crate) fn failure(&self) -> Option<FenceFailure> {
        if self.failed.load(Ordering::Acquire) {
            // A poisoned lock holds consistent waiters; see `fail`.
            self.waiters
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .failure
                .clone()
        } else {
            None
        }
    }
    pub(crate) fn failed(&self, value: u64) -> Option<FenceFailure> {
        self.failure().filter(|_| !self.reached(value))
    }
    fn check(&self, value: u64) -> Result<(), HostDriverError> {
        if let Some(failure) = self.failed(value) {
            return Err(Box::new(failure));
        }
        Ok(())
    }
    /// Creates an event that guest threads wait on inside a host function and the executor
    /// signals: a queue's batch return, and room in the work transport.
    pub(crate) fn host_wait_event(&self) -> (jinnxd_kernel::ReadableEvent, WritableEvent) {
        event_pair(&self.wake)
    }
    /// Waits the calling guest thread, inside a host function, until `value` completes or
    /// `timeout` nanoseconds pass; `u64::MAX` waits without end.
    pub(crate) fn wait(&self, value: u64, timeout: u64) -> Result<Reached, HostDriverError> {
        if self.reached(value) {
            return Ok(Reached::Already);
        }
        self.check(value)?;
        if let Some(slot) = self.slot(value) {
            slot.waited.store(true, Ordering::Release);
        }
        self.wake_executor();
        if timeout == 0 {
            return Ok(Reached::TimedOut);
        }
        let (readable, writable) = event_pair(&self.wake);
        let token = {
            // A poisoned lock holds consistent waiters; see `fail`.
            let mut waiters = self.waiters.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(failure) = waiters.failure.as_ref() {
                return Err(Box::new(failure.clone()));
            }
            let token = waiters.next_token;
            waiters.next_token += 1;
            waiters.list.push((token, value, writable));
            token
        };
        // A completion between the first check and the registration found no waiter.
        if self.reached(value) {
            self.forget(token);
            return Ok(Reached::Now);
        }
        let mut remaining = timeout;
        let end = loop {
            let slice = remaining.min(i64::MAX as u64);
            let end = wait_in_host_function(
                &readable,
                if timeout == u64::MAX {
                    -1
                } else {
                    slice as i64
                },
            );
            if matches!(end, Ok(HostWait::TimedOut)) && remaining > slice {
                remaining -= slice;
            } else {
                break end;
            }
        };
        if !matches!(end, Ok(HostWait::Signaled)) {
            self.forget(token);
        }
        self.check(value)?;
        Ok(match end? {
            HostWait::Signaled => Reached::Now,
            HostWait::TimedOut if self.reached(value) => Reached::Now,
            HostWait::TimedOut => Reached::TimedOut,
            HostWait::Interrupted => Reached::Interrupted,
        })
    }
    fn forget(&self, token: u64) {
        // A poisoned lock holds consistent waiters; see `fail`.
        self.waiters
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .list
            .retain(|(waiting, _, _)| *waiting != token);
    }
}

#[cold]
fn fence_capacity(entry: &'static str) -> HostDriverError {
    super::unsupported::unsupported(entry, "more than 4096 incomplete fences")
}
