use crate::{scheduler_lock::SchedulerLock, thread::ThreadId};
use jinnxd_common::host_time::HostInstant;
use jinnxd_cpu::dispatch::lifecycle::ExecutionControl;
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Condvar, Mutex, OnceLock, Weak,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence},
    },
    thread::JoinHandle,
    time::Duration,
};

/// One host thread's wake target. A waiter takes a token before checking its
/// condition and parks until a later `unpark`, so no wake is lost in between.
#[derive(Default)]
pub(crate) struct Parker {
    count: Mutex<u64>,
    changed: Condvar,
}
impl Parker {
    pub(crate) fn token(&self) -> u64 {
        *self.count.lock().unwrap()
    }
    pub(crate) fn wait_after(&self, token: u64) {
        let mut count = self.count.lock().unwrap();
        while *count == token {
            count = self.changed.wait(count).unwrap();
        }
    }
    pub(crate) fn unpark(&self) {
        let mut count = self.count.lock().unwrap();
        *count = count.wrapping_add(1);
        drop(count);
        self.changed.notify_all();
    }
}

/// Parkers to wake when an owner's state changes. Watches end with their
/// guards; entries of dropped parkers are skipped.
/// Sequentially consistent fences after registration and state publication
/// prevent both sides from missing the other before the watcher decides to park.
#[derive(Default)]
pub(crate) struct ParkerList {
    next: AtomicU64,
    entries: Mutex<BTreeMap<u64, Weak<Parker>>>,
    observers: AtomicUsize,
}
impl ParkerList {
    pub(crate) fn watch(self: &Arc<Self>, parker: &Arc<Parker>) -> ParkerWatch {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        self.entries
            .lock()
            .unwrap()
            .insert(id, Arc::downgrade(parker));
        self.observers.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        ParkerWatch {
            list: self.clone(),
            id,
        }
    }
    pub(crate) fn notify(&self) {
        fence(Ordering::SeqCst);
        if self.observers.load(Ordering::Acquire) == 0 {
            return;
        }
        let parkers: Vec<_> = self
            .entries
            .lock()
            .unwrap()
            .values()
            .filter_map(Weak::upgrade)
            .collect();
        for parker in parkers {
            parker.unpark();
        }
    }
}
pub(crate) struct ParkerWatch {
    list: Arc<ParkerList>,
    id: u64,
}
impl Drop for ParkerWatch {
    fn drop(&mut self) {
        self.list.entries.lock().unwrap().remove(&self.id);
        self.list.observers.fetch_sub(1, Ordering::Release);
    }
}

/// Observers on other threads wait for process-side publication without polling.
pub(crate) struct ProcessEvent {
    drivers: Arc<ParkerList>,
}
impl ProcessEvent {
    pub(crate) fn watch(&self, parker: &Arc<Parker>) -> ParkerWatch {
        self.drivers.watch(parker)
    }
    pub(crate) fn notify(&self) {
        self.drivers.notify();
    }
}

/// Wakes collected by one scheduler transaction and delivered after unlocking.
#[derive(Default)]
pub(crate) struct Outbox {
    pub(crate) events: Vec<Arc<crate::thread::SchedulingContext>>,
    pub(crate) processes: Vec<u64>,
}
impl Outbox {
    pub(crate) fn is_empty(&self) -> bool {
        self.events.is_empty() && self.processes.is_empty()
    }
}

enum PreemptionUpdate {
    At(u64),
    AfterWork(u64),
}
struct TimerState {
    deadline: Option<HostInstant>,
    wait_deadline: Option<HostInstant>,
    closed: bool,
}
struct Inner {
    faulted: AtomicBool,
    controls: Mutex<BTreeMap<ThreadId, Arc<ExecutionControl>>>,
    processes: Mutex<BTreeMap<u64, Weak<ProcessEvent>>>,
    host_watchers: Arc<ParkerList>,
    // The scheduler consumes an armed quantum under its lock. The rotating
    // guard rearms only after its post-unlock notifications have finished.
    preemption_armed: AtomicBool,
    preemption_deadline: AtomicU64,
    advanced_time: AtomicU64,
    timer: Mutex<TimerState>,
    timer_changed: Condvar,
    #[cfg(target_os = "windows")]
    timer_precise: Arc<crate::timer::platform::precise_wait::PrecisionEvent>,
    lock: OnceLock<Weak<SchedulerLock>>,
    epoch: HostInstant,
}

/// Foreign operations acquire their owning scheduler and change thread state
/// in that transaction. Its release performs the normal scheduling handoff.
#[derive(Clone)]
pub struct SchedulerWake {
    inner: Arc<Inner>,
}

impl Default for SchedulerWake {
    fn default() -> Self {
        Self {
            inner: Arc::new(Inner {
                faulted: AtomicBool::new(false),
                controls: Mutex::new(BTreeMap::new()),
                processes: Mutex::new(BTreeMap::new()),
                host_watchers: Arc::default(),
                preemption_armed: AtomicBool::new(false),
                preemption_deadline: AtomicU64::new(0),
                advanced_time: AtomicU64::new(0),
                timer: Mutex::new(TimerState {
                    deadline: None,
                    wait_deadline: None,
                    closed: false,
                }),
                timer_changed: Condvar::new(),
                #[cfg(target_os = "windows")]
                timer_precise: Arc::default(),
                lock: OnceLock::new(),
                epoch: HostInstant::now(),
            }),
        }
    }
}

impl SchedulerWake {
    pub(crate) fn bind(&self, lock: Weak<SchedulerLock>) {
        let _timer = self.inner.timer.lock().unwrap();
        assert!(
            self.inner.lock.set(lock).is_ok(),
            "a scheduler belongs to one lock"
        );
        self.inner.timer_changed.notify_all();
    }
    pub fn signal<T: crate::synchronization::WaitSource + ?Sized>(&self, object: &Arc<T>) {
        self.with_scheduler(|scheduler| {
            object.signal(scheduler);
        });
    }
    pub fn cancel_synchronization(&self, id: ThreadId) {
        self.with_scheduler(|scheduler| {
            scheduler.apply_foreign(id, |scheduler| scheduler.cancel_synchronization(id));
        });
    }
    pub fn request_termination(&self, id: ThreadId) {
        self.with_scheduler(|scheduler| {
            scheduler.apply_foreign(id, |scheduler| scheduler.request_termination(id));
        });
    }
    /// Foreign entry points acquire the scheduler once. Code that already owns
    /// a transaction calls the corresponding Scheduler operation directly.
    pub(crate) fn with_scheduler<R>(
        &self,
        operation: impl FnOnce(&mut crate::Scheduler) -> R,
    ) -> R {
        let lock = self
            .inner
            .lock
            .get()
            .and_then(Weak::upgrade)
            .expect("foreign scheduler operations require their owning lock");
        assert!(
            !lock.held_by_current_thread(),
            "pass the active scheduler transaction"
        );
        let mut scheduler = lock.lock().unwrap();
        operation(&mut scheduler)
    }
    fn time_up(&self) {
        // The timer retains a weak scheduler owner to avoid a worker cycle.
        // Expiry can race destruction after the final kernel owner is released.
        if let Some(lock) = self.inner.lock.get().and_then(Weak::upgrade) {
            lock.lock().unwrap().commit();
        }
    }
    pub fn elapsed_ns(&self) -> u64 {
        HostInstant::now()
            .as_nanos()
            .saturating_sub(self.inner.epoch.as_nanos())
    }
    pub fn notify_idle_cores(&self) {
        if let Some(lock) = self.inner.lock.get().and_then(Weak::upgrade) {
            lock.notify_idle_cores();
        }
    }
    /// Interrupt actual thread controls for session pause and stop.
    pub fn interrupt_all(&self) {
        let controls: Vec<_> = self
            .inner
            .controls
            .lock()
            .unwrap()
            .values()
            .cloned()
            .collect();
        for control in controls {
            control.request_interrupt();
        }
    }
    pub(crate) fn process_event(&self, process_id: u64) -> Arc<ProcessEvent> {
        let event = Arc::new(ProcessEvent {
            drivers: Arc::default(),
        });
        let mut processes = self.inner.processes.lock().unwrap();
        processes.retain(|_, event| event.strong_count() != 0);
        processes.insert(process_id, Arc::downgrade(&event));
        event
    }
    pub(crate) fn notify_process(&self, process_id: u64) {
        let event = self
            .inner
            .processes
            .lock()
            .unwrap()
            .get(&process_id)
            .and_then(Weak::upgrade);
        if let Some(event) = event {
            event.notify();
        }
    }
    /// Host drivers that observe hosted callback returns.
    pub(crate) fn host_watchers(&self) -> &Arc<ParkerList> {
        &self.inner.host_watchers
    }
    pub(crate) fn set_faulted(&self, faulted: bool) {
        self.inner.faulted.store(faulted, Ordering::Release);
    }
    /// Whether a committed request faulted for some process; a process's
    /// drivers then take its fault under the scheduler lock.
    pub(crate) fn has_faults(&self) -> bool {
        self.inner.faulted.load(Ordering::Acquire)
    }
    pub(crate) fn deliver_outbox(&self, outbox: Outbox) {
        for event in outbox.events {
            event.event.set();
        }
        for process in outbox.processes {
            self.notify_process(process);
        }
    }
    pub(crate) fn is_bound(&self) -> bool {
        self.inner.lock.get().is_some()
    }
    pub(crate) fn register(&self, id: ThreadId, control: Arc<ExecutionControl>) {
        self.inner.controls.lock().unwrap().insert(id, control);
    }
    pub(crate) fn remove(&self, id: ThreadId) {
        self.inner.controls.lock().unwrap().remove(&id);
    }
    pub(crate) fn preemption_deadline(&self) -> Option<u64> {
        self.inner
            .preemption_armed
            .load(Ordering::Acquire)
            .then(|| self.inner.preemption_deadline.load(Ordering::Relaxed))
    }
    // The scheduler lock serializes consumption. Until the consuming guard
    // rearms, other transactions see disarmed state and cannot own a rearm.
    pub(crate) fn consume_preemption(&self, now: u64) -> bool {
        if self
            .preemption_deadline()
            .is_some_and(|deadline| deadline <= now)
        {
            self.inner.preemption_armed.store(false, Ordering::Release);
            true
        } else {
            false
        }
    }
    pub(crate) fn start_preemption(&self, deadline: u64) {
        self.update_timer(None, Some(PreemptionUpdate::At(deadline)));
    }
    #[cfg(test)]
    pub(crate) fn stop_preemption(&self) {
        self.inner.preemption_armed.store(false, Ordering::Release);
    }
    pub(crate) fn advance_time(&self, now: u64) {
        self.inner.advanced_time.fetch_max(now, Ordering::Relaxed);
    }
    pub(crate) fn rearm_after_release(&self, now: u64) {
        self.rearm_preemption(now);
    }
    pub(crate) fn same_kernel(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
    pub(crate) fn rearm_preemption(&self, now: u64) {
        self.update_timer(None, Some(PreemptionUpdate::AfterWork(now)));
    }
    pub(crate) fn arm_after_preemption(&self, wait: Option<u64>, now: u64) {
        self.update_timer(Some(wait), Some(PreemptionUpdate::AfterWork(now)));
    }
    /// Updating wait timers cannot overwrite a quantum rearmed after release.
    /// Both lanes are combined under the existing timer mutex. Only an earlier
    /// combined deadline wakes the timer driver.
    pub(crate) fn arm(&self, deadline: Option<u64>) {
        self.update_timer(Some(deadline), None);
    }
    fn update_timer(&self, wait: Option<Option<u64>>, preemption: Option<PreemptionUpdate>) {
        let mut timer = self.inner.timer.lock().unwrap();
        if let Some(wait) = wait {
            timer.wait_deadline =
                wait.and_then(|ns| self.inner.epoch.checked_add(Duration::from_nanos(ns)));
        }
        if let Some(update) = preemption {
            let deadline = match update {
                PreemptionUpdate::At(deadline) => deadline,
                PreemptionUpdate::AfterWork(now) => now
                    .max(self.inner.advanced_time.load(Ordering::Relaxed))
                    .max(self.elapsed_ns())
                    .saturating_add(crate::scheduler::ROUND_ROBIN_QUANTUM_NS),
            };
            self.inner
                .preemption_deadline
                .store(deadline, Ordering::Relaxed);
            self.inner.preemption_armed.store(true, Ordering::Release);
        }
        let quantum = self
            .preemption_deadline()
            .and_then(|ns| self.inner.epoch.checked_add(Duration::from_nanos(ns)));
        let deadline = match (timer.wait_deadline, quantum) {
            (Some(wait), Some(quantum)) => Some(wait.min(quantum)),
            (wait, quantum) => wait.or(quantum),
        };
        let earlier = match (deadline, timer.deadline) {
            (Some(next), Some(current)) => next < current,
            (Some(_), None) => true,
            (None, _) => false,
        };
        timer.deadline = deadline;
        drop(timer);
        if earlier {
            #[cfg(target_os = "windows")]
            self.inner.timer_precise.change();
            self.inner.timer_changed.notify_all();
        }
    }
}

pub(crate) struct TimerDriver {
    wake: SchedulerWake,
    worker: Option<JoinHandle<()>>,
    #[cfg(target_os = "linux")]
    clock: crate::timer::platform::HostClock,
    #[cfg(target_os = "windows")]
    clock: Arc<crate::timer::platform::HostClock>,
}

impl TimerDriver {
    pub(crate) fn new(wake: SchedulerWake) -> std::io::Result<Self> {
        let clock = crate::timer::platform::HostClock::new(wake.inner.epoch)?;
        #[cfg(target_os = "windows")]
        let clock = Arc::new(clock);
        #[cfg(target_os = "windows")]
        let timer_clock = clock.clone();
        let timer_wake = SchedulerWake {
            inner: wake.inner.clone(),
        };
        let worker = std::thread::Builder::new()
            .name("kernel-timer".into())
            .spawn(move || {
                crate::timer::platform::request_minimum_timer_slack();
                let inner = &timer_wake.inner;
                let mut timer = inner.timer.lock().unwrap();
                while !timer.closed {
                    if inner.lock.get().is_none() {
                        timer = inner.timer_changed.wait(timer).unwrap();
                        continue;
                    }
                    let Some(deadline) = timer.deadline else {
                        timer = inner.timer_changed.wait(timer).unwrap();
                        continue;
                    };
                    let now = HostInstant::now();
                    if deadline > now {
                        #[cfg(target_os = "linux")]
                        {
                            timer = inner
                                .timer_changed
                                .wait_timeout(timer, deadline.duration_since(now))
                                .unwrap()
                                .0;
                        }
                        #[cfg(target_os = "windows")]
                        {
                            let token = inner.timer_precise.token();
                            let revision = inner.timer_precise.revision();
                            // Arm and shutdown must remain able to update the
                            // deadline throughout blocking and the final tail.
                            drop(timer);
                            timer_clock.wait_until(deadline, &inner.timer_precise, token, revision);
                            timer = inner.timer.lock().unwrap();
                        }
                        continue;
                    }
                    timer.deadline = None;
                    drop(timer);
                    // The lock release runs the time-up and preemption step and
                    // wakes only the cores and threads it changed.
                    timer_wake.time_up();
                    timer = inner.timer.lock().unwrap();
                }
            })?;
        Ok(Self {
            wake,
            worker: Some(worker),
            clock,
        })
    }

    pub(crate) fn deadline(&self, timeout: i64) -> std::io::Result<u64> {
        self.clock.deadline(timeout)
    }
}

impl Drop for TimerDriver {
    fn drop(&mut self) {
        self.wake.inner.timer.lock().unwrap().closed = true;
        #[cfg(target_os = "windows")]
        self.wake.inner.timer_precise.change();
        self.wake.inner.timer_changed.notify_all();
        if let Some(worker) = self.worker.take() {
            // The timer thread can release the last scheduler owner itself.
            if worker.thread().id() != std::thread::current().id() {
                let _ = worker.join();
            }
        }
    }
}

#[cfg(test)]
mod timer_tests {
    use super::*;

    #[test]
    fn delayed_wait_update_preserves_release_side_quantum() {
        let wake = SchedulerWake::default();
        wake.start_preemption(0);
        assert!(wake.consume_preemption(0));
        let (staged, ready) = std::sync::mpsc::sync_channel(0);
        let (resume, resumed) = std::sync::mpsc::sync_channel(0);
        let waiting = wake.clone();
        let worker = std::thread::spawn(move || {
            // The scheduler computed this cancellation before release rearmed.
            let wait_deadline = None;
            staged.send(()).unwrap();
            resumed.recv().unwrap();
            waiting.arm(wait_deadline);
        });
        ready.recv_timeout(Duration::from_secs(2)).unwrap();
        wake.advance_time(1_000_000_000);
        wake.rearm_preemption(0);
        let deadline = wake.preemption_deadline().unwrap();
        assert!(deadline >= 1_010_000_000);
        resume.send(()).unwrap();
        worker.join().unwrap();
        assert_eq!(wake.preemption_deadline(), Some(deadline));
        assert_eq!(
            wake.inner.timer.lock().unwrap().deadline,
            wake.inner.epoch.checked_add(Duration::from_nanos(deadline))
        );
        wake.arm(Some(deadline - 1));
        assert_eq!(
            wake.inner.timer.lock().unwrap().deadline,
            wake.inner
                .epoch
                .checked_add(Duration::from_nanos(deadline - 1))
        );
        wake.arm(None);
        assert!(!wake.consume_preemption(deadline - 1));
        assert!(wake.consume_preemption(deadline));
    }
}

/// Native owner completion is independent of kernel synchronization sources.
#[derive(Default)]
pub(crate) struct NativeCompletion {
    finished: Mutex<bool>,
    changed: Condvar,
}
impl NativeCompletion {
    pub(crate) fn set(&self) {
        *self.finished.lock().unwrap() = true;
        self.changed.notify_all();
    }
    pub(crate) fn is_signaled(&self) -> bool {
        *self.finished.lock().unwrap()
    }
    pub(crate) fn wait(&self) {
        let mut finished = self.finished.lock().unwrap();
        while !*finished {
            finished = self.changed.wait(finished).unwrap();
        }
    }
}
