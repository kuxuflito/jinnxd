mod core;
mod priority_queue;
#[cfg(test)]
mod test_support;
use crate::wake::{Outbox, SchedulerWake, TimerDriver};
use crate::{GuestPlatform, platform::MAX_CPU_CORES};
use crate::{KernelError, synchronization::SyncObject, thread::ThreadId, timer::TimerQueue};
pub(crate) use core::{CoreState, CoreThread};
use jinnxd_cpu::dispatch::lifecycle::ExecutionControl;
use priority_queue::PriorityQueue;
use rustc_hash::FxHashMap;
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};
#[cfg(test)]
pub(crate) use test_support::reset_manual_scheduler;

pub const PRIORITIES: usize = 64;
pub(crate) const ROUND_ROBIN_QUANTUM_NS: u64 = 10_000_000;
/// Threads below this priority, the kernel message dispatching threads, stay out
/// of load balancing.
const MIN_BALANCED_PRIORITY: i32 = 2;

/// The priority whose threads a core rotates at each preemption tick.
fn preemption_priority(core: usize) -> usize {
    const SYSTEM_CORE: usize = 3;
    if core == SYSTEM_CORE { 63 } else { 59 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedulerError {
    Kernel(KernelError),
    /// A negative signed priority reached a priority queue index. A guest that
    /// reaches this halts the process; the scheduler does not choose a priority.
    PriorityIndex(i32),
    /// The target's own node would be added twice to its pinned waiter list.
    /// A guest that reaches this halts the process.
    PinnedWaiterNode(ThreadId),
    /// A native host counter failed while registering a kernel timer.
    ClockFailure(i32),
    /// A thread node was removed or inserted through a queue it does not belong
    /// to, which a skipped affinity relocation can cause. The process faults.
    QueueNode {
        thread: ThreadId,
        core: usize,
    },
}

impl From<KernelError> for SchedulerError {
    fn from(error: KernelError) -> Self {
        Self::Kernel(error)
    }
}

impl std::fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Kernel(error) => {
                write!(f, "kernel scheduling returned {:#x}", error.result_code())
            }
            Self::PriorityIndex(priority) => {
                write!(f, "priority queue index is negative: {priority}")
            }
            Self::PinnedWaiterNode(thread) => write!(
                f,
                "pinned waiter node is already linked for thread {}",
                thread.0
            ),
            Self::ClockFailure(code) => write!(f, "native timer counter failed: {code}"),
            Self::QueueNode { thread, core } => write!(
                f,
                "scheduling node for thread {} does not belong to core {core}'s queue",
                thread.0
            ),
        }
    }
}
impl std::error::Error for SchedulerError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadStatus {
    Initialized,
    Runnable,
    Waiting,
    Exited,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseReason {
    Process = 0x10,
    Thread = 0x20,
    Debug = 0x40,
    Backtrace = 0x80,
    KernelInit = 0x100,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitCompletion {
    pub result: Result<(), KernelError>,
    pub index: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitStart {
    Ready(WaitCompletion),
    Pending,
}

pub struct SchedulingThread {
    pub process_id: u64,
    pub status: ThreadStatus,
    pub base_priority: i32,
    pub dynamic_priority: i32,
    pub preferred_core: i32,
    pub affinity: u64,
    pub active_core: i32,
    pub last_scheduled: u64,
    pub(crate) cpu_time_ns: Arc<AtomicU64>,
    pub termination_requested: bool,
    termination_flag: Option<Arc<AtomicBool>>,
    pub(crate) control: Arc<ExecutionControl>,
    pub(crate) context: Arc<crate::thread::SchedulingContext>,
    pub(crate) pause: u16,
    pause_permission: u16,
    effective_pause: u16,
    pub(crate) cancel_pending: bool,
    pub(crate) wait: Option<Wait>,
    completed_wait: Option<Wait>,
    pub(crate) completion: Option<WaitCompletion>,
    pub(crate) mutex_owner: Option<ThreadId>,
    pub(crate) mutex_waiters: Vec<ThreadId>,
    pub(crate) mutex_address: u64,
    pub(crate) mutex_handle: u32,
    pub(crate) pinned: Option<(i32, i32, u64)>,
    pinned_waiter_registered: bool,
    retirement_pending: bool,
    hosted: bool,
    queue_slot: usize,
}

impl SchedulingThread {
    pub(crate) fn is_runnable(&self) -> bool {
        self.status == ThreadStatus::Runnable && self.effective_pause == 0
    }
    fn set_pause(&mut self, pause: u16) {
        self.pause = pause;
        self.context.set_pause_requested(pause != 0);
    }
}

pub(crate) struct Wait {
    pub(crate) objects: Vec<Arc<SyncObject>>,
    pub(crate) kind: WaitKind,
    timer: Option<(u64, u64)>,
    condition_list: Option<Arc<crate::synchronization::ThreadConditionList>>,
    _subscriptions: Vec<crate::synchronization::SyncSubscription>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WaitKind {
    Objects,
    Sleep,
    Mutex,
    Condition(u64),
    Address(u64),
    External,
}

/// The owner performs kernel operations through one mutable transaction. Guest
/// contexts remain in their Process, so selecting a thread never borrows CPU state.
pub struct Scheduler {
    pub(crate) threads: FxHashMap<ThreadId, SchedulingThread>,
    pinned_threads: BTreeMap<(u64, usize), ThreadId>,
    queue: PriorityQueue,
    /// Set by a mutation that needs the next critical-section leave to select
    /// threads again.
    pub(crate) thread_reselection_requested: bool,
    pub(crate) platform: GuestPlatform,
    selected: Box<[Option<ThreadId>]>,
    pub(crate) cores: Box<[Arc<CoreState>]>,
    timers: TimerQueue<ThreadId>,
    now: u64,
    wake: SchedulerWake,
    timer_driver: Option<TimerDriver>,
    preemption_pending: bool,
    pub(crate) conditions: BTreeMap<(u64, u64), Vec<ThreadId>>,
    pub(crate) addresses: BTreeMap<(u64, u64), Vec<ThreadId>>,
    outbox: Outbox,
    /// Faults met while committing published requests, kept for the process
    /// that owns the faulting thread.
    faults: BTreeMap<Option<u64>, SchedulerError>,
}

impl Scheduler {
    pub(crate) fn new(platform: GuestPlatform) -> Self {
        Self {
            threads: FxHashMap::default(),
            pinned_threads: BTreeMap::new(),
            queue: PriorityQueue::new(platform.core_count()),
            thread_reselection_requested: false,
            platform,
            selected: vec![None; platform.core_count()].into_boxed_slice(),
            cores: (0..platform.core_count()).map(|_| Arc::default()).collect(),
            timers: TimerQueue::default(),
            now: 0,
            wake: SchedulerWake::default(),
            timer_driver: None,
            preemption_pending: false,
            conditions: BTreeMap::new(),
            addresses: BTreeMap::new(),
            outbox: Outbox::default(),
            faults: BTreeMap::new(),
        }
    }

    pub(crate) fn realtime(platform: GuestPlatform) -> std::io::Result<Self> {
        let mut scheduler = Self::new(platform);
        scheduler.timer_driver = Some(TimerDriver::new(scheduler.wake.clone())?);
        scheduler.wake.start_preemption(ROUND_ROBIN_QUANTUM_NS);
        scheduler.arm_timer();
        Ok(scheduler)
    }
    pub fn wake_handle(&self) -> SchedulerWake {
        self.wake.clone()
    }
    pub(crate) fn owns_source(&self, source: &crate::synchronization::SourceState) -> bool {
        self.wake.same_kernel(source.wake())
    }
    pub fn elapsed_ns(&self) -> u64 {
        self.wake.elapsed_ns()
    }
    /// Expires due timers. Faults are kept
    /// for the process owning the faulting thread; this returns the first kept
    /// fault of any process, for single-owner callers.
    pub fn poll(&mut self) -> Result<(), SchedulerError> {
        self.commit();
        self.take_any_fault()
    }
    fn take_any_fault(&mut self) -> Result<(), SchedulerError> {
        let fault = self.faults.pop_first().map(|(_, fault)| fault);
        self.wake.set_faulted(!self.faults.is_empty());
        fault.map_or(Ok(()), Err)
    }
    pub(crate) fn take_fault(&mut self, process_id: u64) -> Result<(), SchedulerError> {
        let fault = self.faults.remove(&Some(process_id));
        self.wake.set_faulted(!self.faults.is_empty());
        fault.map_or(Ok(()), Err)
    }
    pub(crate) fn commit(&mut self) {
        let now = self.elapsed_ns();
        self.expire(now, &mut |scheduler, id, error| {
            scheduler.record_fault(id, error);
            true
        });
    }
    /// Keeps a fault for the owning process and wakes its drivers, which halt
    /// it; requests of other publishers keep committing.
    fn record_fault(&mut self, id: ThreadId, error: SchedulerError) {
        let process = self.threads.get(&id).map(|thread| thread.process_id);
        self.faults.entry(process).or_insert(error);
        self.wake.set_faulted(true);
        if let Some(thread) = self.threads.get(&id) {
            thread.control.request_interrupt();
            self.outbox.events.push(thread.context.clone());
        }
        if let Some(process) = process {
            self.notify_process(process);
        }
    }
    /// Ignores kernel request errors; records other errors as process faults.
    pub(crate) fn apply_foreign(
        &mut self,
        id: ThreadId,
        operation: impl FnOnce(&mut Self) -> Result<(), SchedulerError>,
    ) {
        if let Err(error) = operation(self)
            && !matches!(error, SchedulerError::Kernel(_))
        {
            self.record_fault(id, error);
        }
    }
    pub(crate) fn take_outbox(&mut self) -> Outbox {
        std::mem::take(&mut self.outbox)
    }
    fn arm_timer(&self) {
        if self.timer_driver.is_some() {
            self.wake.arm(self.next_deadline());
        }
    }

    pub fn register(
        &mut self,
        id: ThreadId,
        process_id: u64,
        priority: u8,
        core: usize,
        control: Arc<ExecutionControl>,
    ) -> Result<(), KernelError> {
        self.register_context(id, process_id, priority, core, control, Arc::default())
    }
    pub(crate) fn register_context(
        &mut self,
        id: ThreadId,
        process_id: u64,
        priority: u8,
        core: usize,
        control: Arc<ExecutionControl>,
        context: Arc<crate::thread::SchedulingContext>,
    ) -> Result<(), KernelError> {
        if core >= self.platform.core_count() {
            return Err(KernelError::InvalidCpuCore);
        }
        if self.threads.contains_key(&id) {
            return Err(KernelError::InvalidState);
        }
        context.current_core.store(core as i32, Ordering::Release);
        self.wake.register(id, control.clone());
        self.threads.insert(
            id,
            SchedulingThread {
                process_id,
                status: ThreadStatus::Initialized,
                base_priority: i32::from(priority),
                dynamic_priority: i32::from(priority),
                preferred_core: core as i32,
                affinity: 1 << core,
                active_core: core as i32,
                last_scheduled: 0,
                cpu_time_ns: Arc::default(),
                termination_requested: false,
                termination_flag: None,
                control,
                context,
                pause: 0,
                pause_permission: u16::MAX,
                effective_pause: 0,
                cancel_pending: false,
                wait: None,
                completed_wait: None,
                completion: None,
                mutex_owner: None,
                mutex_waiters: Vec::new(),
                mutex_address: 0,
                mutex_handle: 0,
                pinned: None,
                pinned_waiter_registered: false,
                retirement_pending: false,
                hosted: false,
                queue_slot: self.queue.register(id),
            },
        );
        Ok(())
    }

    pub fn thread(&self, id: ThreadId) -> Result<&SchedulingThread, KernelError> {
        self.threads.get(&id).ok_or(KernelError::InvalidHandle)
    }
    /// The current core follows the actual context handoff, independently of affinity.
    pub fn calling_core(&self, id: ThreadId) -> Result<i32, KernelError> {
        Ok(self
            .thread(id)?
            .context
            .current_core
            .load(Ordering::Acquire))
    }
    pub(crate) fn context_owned(&self, id: ThreadId) -> bool {
        self.threads
            .get(&id)
            .is_some_and(|thread| thread.context.is_owned())
    }
    /// Retained IPC contexts can observe termination without retaining mutable
    /// execution state or the thread's resource reservation in the scheduler.
    pub fn attach_termination_flag(
        &mut self,
        id: ThreadId,
        flag: Arc<AtomicBool>,
    ) -> Result<(), KernelError> {
        let thread = self.thread_mut(id)?;
        if thread.termination_requested {
            flag.store(true, Ordering::Release);
        }
        thread.termination_flag = Some(flag);
        Ok(())
    }
    pub(crate) fn unregister(&mut self, id: ThreadId) -> Result<(), KernelError> {
        if self.context_owned(id)
            || !matches!(
                self.thread(id)?.status,
                ThreadStatus::Initialized | ThreadStatus::Exited
            )
        {
            return Err(KernelError::InvalidState);
        }
        self.queue.unregister(self.thread(id)?.queue_slot);
        self.wake.remove(id);
        self.threads.remove(&id);
        Ok(())
    }
    /// The process calls this when the last kernel reference to the thread is released.
    /// Exiting execution alone does not release mutex waiters.
    pub fn retire(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        if !matches!(
            self.thread(id)?.status,
            ThreadStatus::Initialized | ThreadStatus::Exited
        ) || self.thread(id)?.retirement_pending
        {
            return Err(KernelError::InvalidState.into());
        }
        let waiters = self.thread(id)?.mutex_waiters.clone();
        for waiter in waiters {
            let thread = self.thread_mut(waiter)?;
            thread.mutex_owner = None;
            if let Some(saved) = &mut thread.pinned {
                saved.1 = 0;
            }
            self.complete_wait(waiter, Err(KernelError::InvalidState), -1)?;
        }
        // Exit destroys the last kernel reference inside its SVC, before the
        // native invocation returns. Only scheduler metadata survives that claim.
        // The owning process's drivers clean up its retired thread.
        self.notify_process(self.thread(id)?.process_id);
        self.touch(id);
        if self.context_owned(id) {
            self.thread_mut(id)?.retirement_pending = true;
        } else {
            self.unregister(id)?;
        }
        Ok(())
    }
    pub(crate) fn thread_mut(
        &mut self,
        id: ThreadId,
    ) -> Result<&mut SchedulingThread, KernelError> {
        self.threads.get_mut(&id).ok_or(KernelError::InvalidHandle)
    }
    /// The core's selected thread as of the last selection.
    pub fn selected(&self, core: usize) -> Option<ThreadId> {
        self.selected.get(core).copied().flatten()
    }

    pub fn start(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        let thread = self.thread_mut(id)?;
        if thread.termination_requested {
            return Err(KernelError::ThreadTerminating.into());
        }
        if thread.status != ThreadStatus::Initialized {
            return Err(KernelError::InvalidState.into());
        }
        thread.status = ThreadStatus::Runnable;
        self.touch(id);
        self.enqueue(id, false)?;
        self.thread_reselection_requested = true;
        Ok(())
    }

    /// Hosted threads run host callbacks: they block on their runnable state and
    /// never enter the guest priority queues or acquire a guest CPU core.
    pub fn make_hosted(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        if self.context_owned(id) {
            return Err(KernelError::InvalidState.into());
        }
        if self.thread(id)?.hosted {
            return Ok(());
        }
        if self.runnable(id) {
            self.remove_running_queues(id, self.thread(id)?.dynamic_priority)?;
            self.thread_reselection_requested = true;
        }
        self.thread_mut(id)?.hosted = true;
        self.touch(id);
        Ok(())
    }
    /// Hosted admission follows the queue adjustment inside the transaction.
    fn touch(&mut self, id: ThreadId) {
        if let Some(thread) = self.threads.get(&id)
            && thread.hosted
        {
            if thread.is_runnable() {
                thread.context.event.set();
            } else {
                thread.context.event.reset();
            }
        }
    }
    /// The process's drivers recheck its state after this transaction.
    pub(crate) fn notify_process(&mut self, process_id: u64) {
        if self.wake.is_bound() {
            self.outbox.processes.push(process_id);
        } else {
            self.wake.notify_process(process_id);
        }
    }
    pub(crate) fn runnable(&self, id: ThreadId) -> bool {
        self.threads
            .get(&id)
            .is_some_and(|thread| !thread.hosted && thread.is_runnable())
    }
    /// Removes a runnable thread from its scheduled and suggested queues before a
    /// state or priority change.
    pub(crate) fn remove_running_queues(
        &mut self,
        id: ThreadId,
        priority: i32,
    ) -> Result<(), SchedulerError> {
        let thread = self
            .threads
            .get_mut(&id)
            .ok_or(KernelError::InvalidHandle)?;
        let (active, affinity) = (thread.active_core, thread.affinity);
        let slot = thread.queue_slot;
        if active >= 0 {
            self.queue.unschedule(priority, active as usize, slot)?;
        }
        for core in 0..self.platform.core_count() {
            if core as i32 != active && affinity & (1 << core) != 0 {
                self.queue.unsuggest(priority, core, slot)?;
            }
        }
        Ok(())
    }
    /// Removes a thread from the queues of its previous active core and affinity.
    fn remove_affinity_queues(
        &mut self,
        id: ThreadId,
        active: i32,
        affinity: u64,
    ) -> Result<(), SchedulerError> {
        let thread = self
            .threads
            .get_mut(&id)
            .ok_or(KernelError::InvalidHandle)?;
        let priority = thread.dynamic_priority;
        for core in 0..self.platform.core_count() {
            if affinity & (1 << core) == 0 {
                continue;
            }
            if core as i32 == active {
                self.queue.unschedule(priority, core, thread.queue_slot)?;
            } else {
                self.queue.unsuggest(priority, core, thread.queue_slot)?;
            }
        }
        Ok(())
    }
    /// Inserts a runnable thread into its scheduled and suggested queues after a
    /// state or priority change; the current thread is prepended.
    pub(crate) fn enqueue(&mut self, id: ThreadId, prepend: bool) -> Result<(), SchedulerError> {
        if !self.runnable(id) {
            return Ok(());
        }
        let thread = self
            .threads
            .get_mut(&id)
            .ok_or(KernelError::InvalidHandle)?;
        let (priority, active, affinity) =
            (thread.dynamic_priority, thread.active_core, thread.affinity);
        let slot = thread.queue_slot;
        if active >= 0 {
            if prepend {
                self.queue
                    .schedule_prepend(priority, active as usize, slot)?;
            } else {
                self.queue.schedule(priority, active as usize, slot)?;
            }
        }
        for core in 0..self.platform.core_count() {
            if core as i32 != active && affinity & (1 << core) != 0 {
                self.queue.suggest(priority, core, slot)?;
            }
        }
        Ok(())
    }
    /// Inserts a thread into the queues of its new active core and affinity.
    fn enqueue_affinity(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        if !self.runnable(id) {
            return Ok(());
        }
        let thread = self
            .threads
            .get_mut(&id)
            .ok_or(KernelError::InvalidHandle)?;
        let (priority, active, affinity) =
            (thread.dynamic_priority, thread.active_core, thread.affinity);
        for core in 0..self.platform.core_count() {
            if affinity & (1 << core) == 0 {
                continue;
            }
            if core as i32 == active {
                self.queue.schedule(priority, core, thread.queue_slot)?;
            } else {
                self.queue.suggest(priority, core, thread.queue_slot)?;
            }
        }
        Ok(())
    }
    fn adjust_pause(&mut self, id: ThreadId, before: bool) -> Result<(), SchedulerError> {
        let thread = self.thread_mut(id)?;
        let previous = thread.effective_pause;
        thread.effective_pause = thread.pause & thread.pause_permission;
        if previous == thread.effective_pause {
            return Ok(());
        }
        if self.thread(id)?.hosted {
            if self.thread(id)?.effective_pause != 0 {
                self.thread(id)?.control.request_interrupt();
            }
            self.touch(id);
            return Ok(());
        }
        let after = self.runnable(id);
        if before != after {
            if before {
                self.remove_running_queues(id, self.thread(id)?.dynamic_priority)?;
            }
            if after {
                self.enqueue(id, false)?;
            }
            self.thread_reselection_requested = true;
        }
        Ok(())
    }
    fn transfer(&mut self, id: ThreadId, core: i32) {
        let thread = self
            .threads
            .get_mut(&id)
            .expect("a transferred thread is registered");
        self.queue.transfer_to_core(core, thread);
    }

    /// Selects the next thread of every core. The critical-section leave calls it
    /// once, and it selects only when a mutation requested reselection. Returns
    /// the cores whose selected thread changed.
    pub(crate) fn select_threads(&mut self) -> u8 {
        if !std::mem::take(&mut self.thread_reselection_requested) {
            return 0;
        }
        let mut scheduled_cores = 0;
        for core in 0..self.platform.core_count() {
            let thread = self
                .queue
                .first(core)
                .and_then(|first| self.pinned_selection(first, core));
            scheduled_cores |= self.select_thread(core, thread);
        }
        for core in 0..self.platform.core_count() {
            // A core with a scheduled thread needs no load balancing.
            if self.queue.first(core).is_none() {
                scheduled_cores |= self.balance_idle_core(core);
            }
        }
        self.publish_selection(scheduled_cores);
        scheduled_cores
    }
    /// A process's pinned thread replaces the first scheduled thread of its
    /// core while it is runnable.
    fn pinned_selection(&self, first: ThreadId, core: usize) -> Option<ThreadId> {
        let process = self.threads[&first].process_id;
        match self.pinned_threads.get(&(process, core)) {
            // A destroyed pinned thread stays in its process's pinned-thread
            // table. Only its id is retained, without its resources.
            Some(&pinned) => self.runnable(pinned).then_some(pinned),
            None => Some(first),
        }
    }
    /// Moves a suggested thread to an idle core, preferring one that no core
    /// selected; otherwise the first selected thread whose core has another.
    fn balance_idle_core(&mut self, core: usize) -> u8 {
        let mut source_cores = [0; MAX_CPU_CORES];
        let mut sources = 0;
        let mut candidate = None;
        for id in self.queue.suggested_threads(core) {
            let active = self.threads[&id].active_core;
            if active < 0 || self.selected[active as usize] != Some(id) {
                candidate = Some(id);
                break;
            }
            // Each source core selects a different suggested thread.
            source_cores[sources] = active as usize;
            sources += 1;
        }
        if let Some(id) = candidate {
            if self.threads[&id].dynamic_priority < MIN_BALANCED_PRIORITY {
                return 0;
            }
            self.transfer(id, core as i32);
            return self.select_thread(core, Some(id));
        }
        let mut scheduled_cores = 0;
        // Every source core is visited here, including after one moved.
        for source in source_cores.into_iter().take(sources) {
            let second = self.queue.scheduled_threads(source).nth(1);
            if let (Some(second), Some(first)) = (second, self.selected[source]) {
                scheduled_cores |= self.select_thread(source, Some(second));
                self.transfer(first, core as i32);
                scheduled_cores |= self.select_thread(core, Some(first));
            }
        }
        scheduled_cores
    }
    /// Records `next` as the core's selection and returns the core's bit when it
    /// changed.
    fn select_thread(&mut self, core: usize, next: Option<ThreadId>) -> u8 {
        let previous = self.selected[core];
        if previous == next {
            return 0;
        }
        if let Some(previous) = previous
            && let Some(thread) = self.threads.get_mut(&previous)
        {
            thread.last_scheduled = self.wake.elapsed_ns();
        }
        self.selected[core] = next;
        1 << core
    }
    /// Cores read their selection outside the lock; the leave interrupts or wakes
    /// each changed core.
    fn publish_selection(&self, scheduled_cores: u8) {
        for core in 0..self.platform.core_count() {
            if scheduled_cores & (1 << core) == 0 {
                continue;
            }
            let state = &self.cores[core];
            state.owner.lock().unwrap().selected =
                self.selected[core].map(|id| self.core_thread(id));
            state.needs_scheduling.store(true, Ordering::Release);
        }
    }

    fn core_thread(&self, id: ThreadId) -> CoreThread {
        let thread = &self.threads[&id];
        CoreThread {
            id,
            context: thread.context.clone(),
            control: thread.control.clone(),
            cpu_time: thread.cpu_time_ns.clone(),
        }
    }
    pub fn current(&self, core: usize) -> Option<ThreadId> {
        self.cores.get(core).and_then(|core| {
            core.owner
                .lock()
                .unwrap()
                .current
                .as_ref()
                .map(|thread| thread.id)
        })
    }
    pub fn last_context_switch_ns(&self, core: usize) -> Result<u64, KernelError> {
        Ok(self
            .cores
            .get(core)
            .ok_or(KernelError::InvalidCpuCore)?
            .owner
            .lock()
            .unwrap()
            .last_switch)
    }
    pub fn idle_time_ns(&self, core: usize) -> Result<u64, KernelError> {
        let owner = self
            .cores
            .get(core)
            .ok_or(KernelError::InvalidCpuCore)?
            .owner
            .lock()
            .unwrap();
        Ok(owner.idle_time.saturating_add(if owner.current.is_none() {
            self.now.saturating_sub(owner.last_switch)
        } else {
            0
        }))
    }

    pub fn set_priority(
        &mut self,
        id: ThreadId,
        priority: i32,
        current: Option<ThreadId>,
    ) -> Result<(), SchedulerError> {
        let t = self.thread_mut(id)?;
        if let Some(saved) = &mut t.pinned {
            saved.0 = priority;
        } else {
            t.base_priority = priority;
        }
        self.update_inheritance(id, current)?;
        Ok(())
    }

    pub(crate) fn set_affinity(
        &mut self,
        id: ThreadId,
        preferred: i32,
        affinity: u64,
    ) -> Result<(), SchedulerError> {
        if affinity == 0 || affinity & !self.platform.core_mask() != 0 {
            return Err(KernelError::InvalidCpuCore.into());
        }
        let platform = self.platform;
        let t = self.thread_mut(id)?;
        let preferred = if preferred == -3 {
            let unchanged = t.pinned.map_or(t.preferred_core, |s| s.1);
            // The shift count is masked to six bits, so core -1 tests bit 63.
            if affinity & (1 << (unchanged & 63)) == 0 {
                return Err(KernelError::InvalidCombination.into());
            }
            unchanged
        } else {
            preferred
        };
        if preferred < -1 || preferred >= platform.core_count() as i32 {
            return Err(KernelError::InvalidCpuCore.into());
        }
        if preferred >= 0 && affinity & (1 << preferred) == 0 {
            return Err(KernelError::InvalidCombination.into());
        }
        if let Some(saved) = &mut t.pinned {
            saved.1 = preferred;
            saved.2 = affinity;
            return Ok(());
        }
        let old_affinity = t.affinity;
        let old_core = t.active_core;
        t.preferred_core = preferred;
        t.affinity = affinity;
        if old_affinity == affinity {
            return Ok(());
        }
        if t.active_core >= 0 && affinity & (1 << t.active_core) == 0 {
            t.active_core = if preferred >= 0 {
                preferred
            } else {
                63 - affinity.leading_zeros() as i32
            };
        }
        if self.runnable(id) {
            self.remove_affinity_queues(id, old_core, old_affinity)?;
            self.enqueue_affinity(id)?;
            self.thread_reselection_requested = true;
        }
        Ok(())
    }

    pub(crate) fn combine_force_pause(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        if self.thread(id)?.pause == 0 {
            return Ok(());
        }
        let before = self.runnable(id);
        self.adjust_pause(id, before)
    }
    pub fn suspend(&mut self, id: ThreadId, reason: PauseReason) -> Result<(), SchedulerError> {
        self.thread(id)?;
        let before = self.runnable(id);
        let thread = self.thread_mut(id)?;
        thread.set_pause(thread.pause | reason as u16);
        self.adjust_pause(id, before)
    }
    pub fn resume(&mut self, id: ThreadId, reason: PauseReason) -> Result<(), SchedulerError> {
        self.thread(id)?;
        let before = self.runnable(id);
        let thread = self.thread_mut(id)?;
        thread.set_pause(thread.pause & !(reason as u16));
        if self.thread(id)?.pause == 0 {
            self.adjust_pause(id, before)
        } else {
            Ok(())
        }
    }
    pub fn set_activity(&mut self, id: ThreadId, pause: bool) -> Result<(), SchedulerError> {
        let t = self.thread(id)?;
        if !matches!(t.status, ThreadStatus::Runnable | ThreadStatus::Waiting) {
            return Err(KernelError::InvalidState.into());
        }
        if t.termination_requested {
            return Ok(());
        }
        if (t.pause & PauseReason::Thread as u16 != 0) == pause {
            return Err(KernelError::InvalidState.into());
        }
        if pause {
            self.suspend(id, PauseReason::Thread)
        } else {
            self.resume(id, PauseReason::Thread)
        }
    }
    pub fn activity_is_complete(&self, id: ThreadId) -> Result<bool, KernelError> {
        let thread = self.thread(id)?;
        Ok(thread.termination_requested || (thread.pinned.is_none() && !self.context_owned(id)))
    }
    pub(crate) fn affinity_is_complete(&self, id: ThreadId) -> Result<bool, KernelError> {
        let thread = self.thread(id)?;
        Ok(thread.termination_requested
            || !(0..self.platform.core_count())
                .any(|core| self.current(core) == Some(id) && thread.affinity & (1 << core) == 0))
    }
    pub fn block_on_pinned_target(
        &mut self,
        caller: ThreadId,
        target: ThreadId,
        now: &dyn Fn() -> u64,
    ) -> Result<(), SchedulerError> {
        if self.thread(target)?.termination_requested {
            return Ok(());
        }
        if self.thread(caller)?.termination_requested {
            return Err(KernelError::ThreadTerminating.into());
        }
        let thread = self.thread_mut(target)?;
        if thread.pinned.is_none() {
            return Err(KernelError::InvalidState.into());
        }
        if thread.pinned_waiter_registered {
            return Err(SchedulerError::PinnedWaiterNode(target));
        }
        thread.pinned_waiter_registered = true;
        self.wait_external(caller, -1, now)?;
        Ok(())
    }

    pub(crate) fn pin(
        &mut self,
        id: ThreadId,
        core: usize,
        allowed_priorities: u64,
    ) -> Result<(), SchedulerError> {
        if core >= self.platform.core_count() {
            return Err(KernelError::InvalidCpuCore.into());
        }
        if self.thread(id)?.termination_requested {
            return Ok(());
        }
        let process_id = self.thread(id)?.process_id;
        if self.thread(id)?.pinned.is_some() {
            return Err(KernelError::InvalidState.into());
        }
        self.pinned_threads.insert((process_id, core), id);
        let thread = self.thread_mut(id)?;
        let old_core = thread.active_core;
        let old_affinity = thread.affinity;
        thread.pinned = Some((thread.base_priority, thread.preferred_core, thread.affinity));
        thread.active_core = core as i32;
        thread.preferred_core = core as i32;
        thread.affinity = 1 << core;
        if (old_core != core as i32 || old_affinity != 1 << core) && self.runnable(id) {
            self.remove_affinity_queues(id, old_core, old_affinity)?;
            self.enqueue_affinity(id)?;
        }
        let thread = self.thread_mut(id)?;
        thread.base_priority = thread
            .base_priority
            .min(allowed_priorities.trailing_zeros() as i32 - 1);
        self.update_inheritance(id, Some(id))?;
        let before = self.runnable(id);
        self.thread_mut(id)?.pause_permission &= !(PauseReason::Thread as u16);
        self.adjust_pause(id, before)?;
        self.thread_reselection_requested = true;
        Ok(())
    }

    pub fn pinned_thread(&self, process_id: u64, core: usize) -> Option<ThreadId> {
        self.pinned_threads.get(&(process_id, core)).copied()
    }

    pub(crate) fn unpin(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        if self.thread(id)?.termination_requested {
            return Ok(());
        }
        let thread = self.thread_mut(id)?;
        let Some((priority, preferred, affinity)) = thread.pinned.take() else {
            return Ok(());
        };
        let old_core = thread.active_core;
        let old_affinity = thread.affinity;
        thread.preferred_core = preferred;
        thread.affinity = affinity;
        // Queues are relocated only when the restored mask contains the old
        // core. A skipped relocation can later fail a queue-node removal.
        if old_affinity != affinity && affinity & (1 << old_core) != 0 {
            thread.active_core = if preferred >= 0 {
                preferred
            } else {
                63 - affinity.leading_zeros() as i32
            };
            if self.runnable(id) {
                self.remove_affinity_queues(id, old_core, old_affinity)?;
                self.enqueue_affinity(id)?;
            }
        }
        self.thread_mut(id)?.base_priority = priority;
        self.update_inheritance(id, Some(id))?;
        let before = self.runnable(id);
        self.thread_mut(id)?.pause_permission |= PauseReason::Thread as u16;
        self.adjust_pause(id, before)?;
        if self.thread(id)?.pinned_waiter_registered {
            // The target's node was listed while the caller paused.
            // Unpin resumes the target itself and leaves that caller paused.
            let result = self
                .thread(id)?
                .completion
                .map(|completion| completion.result)
                .unwrap_or_else(|| {
                    if self.thread(id).unwrap().wait.as_ref().is_some_and(|wait| {
                        matches!(
                            wait.kind,
                            WaitKind::Objects | WaitKind::Condition(_) | WaitKind::Address(_)
                        )
                    }) {
                        Err(KernelError::TimedOut)
                    } else {
                        Ok(())
                    }
                });
            self.complete_wait(id, result, -1)?;
            self.thread_mut(id)?.pinned_waiter_registered = false;
        }
        self.pinned_threads.retain(|_, pinned| *pinned != id);
        self.thread_reselection_requested = true;
        Ok(())
    }

    pub fn is_context_available(&self, id: ThreadId) -> Result<bool, KernelError> {
        let t = self.thread(id)?;
        if t.pause & PauseReason::Thread as u16 == 0 {
            return Err(KernelError::InvalidState);
        }
        Ok(t.effective_pause & PauseReason::Thread as u16 != 0 && !self.context_owned(id))
    }

    /// Moves the thread to the end of its priority list on its active core and
    /// returns the new first thread there.
    fn rotate(&mut self, id: ThreadId) -> Option<ThreadId> {
        let t = &self.threads[&id];
        if t.active_core < 0 {
            return Some(id);
        }
        if t.dynamic_priority >= PRIORITIES as i32 {
            return None;
        }
        self.queue.reschedule(
            t.dynamic_priority as usize,
            t.active_core as usize,
            t.queue_slot,
        )
    }
    /// `svcSleepThread` yields: mode 0 yields to a thread of the same priority,
    /// -1 also takes a suggested thread from another core, and -2 yields to any
    /// thread.
    pub fn yield_thread(&mut self, id: ThreadId, mode: i64) -> Result<(), KernelError> {
        if !self.runnable(id) {
            return Ok(());
        }
        let core = self.thread(id)?.active_core;
        if core < 0 {
            return Ok(());
        }
        let reselect = match mode {
            0 => self.rotate(id) != Some(id),
            -1 => self.yield_with_load_balancing(id, core),
            -2 => self.yield_to_any_thread(id, core),
            _ => return Err(KernelError::InvalidEnumValue),
        };
        self.thread_reselection_requested |= reselect;
        Ok(())
    }
    fn yield_with_load_balancing(&mut self, id: ThreadId, core: i32) -> bool {
        let next = self.rotate(id).unwrap();
        let priority = self.threads[&id].dynamic_priority;
        let next_thread = &self.threads[&next];
        let (next_scheduled, next_priority) =
            (next_thread.last_scheduled, next_thread.dynamic_priority);
        let candidate =
            self.queue
                .suggested_threads(core as usize)
                .find(|candidate| {
                    let t = &self.threads[candidate];
                    if t.active_core >= 0 {
                        // The selection of the previous leave.
                        let selected = self.selected[t.active_core as usize];
                        if selected == Some(*candidate)
                            || selected.and_then(|id| self.threads.get(&id)).is_some_and(
                                |selected| selected.dynamic_priority < MIN_BALANCED_PRIORITY,
                            )
                        {
                            return false;
                        }
                    }
                    // A candidate scheduled after the next thread is not worth it,
                    // unless its priority is higher.
                    (t.last_scheduled <= next_scheduled || t.dynamic_priority < next_priority)
                        && t.dynamic_priority <= priority
                });
        if let Some(candidate) = candidate {
            self.transfer(candidate, core);
            return true;
        }
        next != id
    }
    fn yield_to_any_thread(&mut self, id: ThreadId, core: i32) -> bool {
        self.transfer(id, -1);
        if self.queue.first(core as usize).is_some() {
            return true;
        }
        let candidate = self
            .queue
            .suggested_threads(core as usize)
            .find_map(|candidate| {
                let source = self.threads[&candidate].active_core;
                if source < 0 {
                    return None;
                }
                let first = self.queue.first(source as usize);
                (first != Some(candidate)).then_some((candidate, first))
            });
        let Some((candidate, first)) = candidate else {
            return true;
        };
        if first.is_none_or(|first| self.threads[&first].dynamic_priority >= MIN_BALANCED_PRIORITY)
        {
            self.transfer(candidate, core);
        }
        candidate != id
    }

    /// One preemption tick: rotates every core's preemption priority.
    pub(crate) fn preempt(&mut self) {
        for core in 0..self.platform.core_count() {
            self.rotate_scheduled_queue(core, preemption_priority(core));
        }
    }
    /// Rotates `priority` on `core` and moves a suggested thread of the same or a
    /// higher priority to the core when it should run there instead.
    fn rotate_scheduled_queue(&mut self, core: usize, priority: usize) {
        let selected = self.queue.first_with_priority(core, priority);
        let next = selected.and_then(|id| self.rotate(id));
        let same_priority = self.preemption_candidate(core, selected, next, |candidate| {
            candidate.dynamic_priority as usize == priority
        });
        if let Some(candidate) = same_priority {
            self.transfer(candidate, core as i32);
        }
        // A core whose best thread does not outrank the preemption priority
        // takes a suggested thread of higher priority.
        if let Some(best) = self.queue.first(core) {
            let best_priority = self.threads[&best].dynamic_priority;
            if best_priority as usize >= priority {
                let higher = self.preemption_candidate(core, selected, next, |candidate| {
                    candidate.dynamic_priority < best_priority
                });
                if let Some(candidate) = higher {
                    self.transfer(candidate, core as i32);
                }
            }
        }
        self.thread_reselection_requested = true;
    }
    fn preemption_candidate(
        &self,
        core: usize,
        selected: Option<ThreadId>,
        next: Option<ThreadId>,
        accepts: impl Fn(&SchedulingThread) -> bool,
    ) -> Option<ThreadId> {
        self.queue.suggested_threads(core).find(|candidate| {
            let t = &self.threads[candidate];
            if t.active_core >= 0 {
                let first = self.queue.first(t.active_core as usize);
                if first == Some(*candidate)
                    || first.is_some_and(|id| {
                        self.threads[&id].dynamic_priority < MIN_BALANCED_PRIORITY
                    })
                {
                    return false;
                }
            }
            // A candidate scheduled after the rotated thread is not worth it.
            let earlier = next == selected
                || next.is_none_or(|next| self.threads[&next].last_scheduled >= t.last_scheduled);
            earlier && accepts(t)
        })
    }

    /// The fallback clock is read only when a timed wait has no native timer driver.
    /// Native deadlines read their host counter at timer registration.
    pub fn wait_any(
        &mut self,
        id: ThreadId,
        objects: Vec<Arc<SyncObject>>,
        timeout: i64,
        now_ns: &dyn Fn() -> u64,
    ) -> Result<WaitStart, SchedulerError> {
        self.thread(id)?;
        if let Some(index) = objects.iter().position(|o| o.is_signaled_in(self)) {
            return Ok(WaitStart::Ready(WaitCompletion {
                result: Ok(()),
                index: index as i32,
            }));
        }
        if timeout == 0 {
            return Ok(WaitStart::Ready(WaitCompletion {
                result: Err(KernelError::TimedOut),
                index: 0,
            }));
        }
        if self.thread(id)?.termination_requested {
            return Ok(WaitStart::Ready(WaitCompletion {
                result: Err(KernelError::ThreadTerminating),
                index: 0,
            }));
        }
        if self.thread(id)?.cancel_pending {
            self.thread_mut(id)?.cancel_pending = false;
            return Ok(WaitStart::Ready(WaitCompletion {
                result: Err(KernelError::Cancelled),
                index: 0,
            }));
        }
        let subscriptions = objects
            .iter()
            .map(|source| source.subscribe_wait(self, id))
            .collect();
        self.begin_registered_wait(
            id,
            Wait {
                objects,
                kind: WaitKind::Objects,
                timer: None,
                condition_list: None,
                _subscriptions: subscriptions,
            },
            timeout,
            now_ns,
        )?;
        Ok(WaitStart::Pending)
    }
    pub fn wait_external(
        &mut self,
        id: ThreadId,
        timeout: i64,
        now_ns: &dyn Fn() -> u64,
    ) -> Result<(), SchedulerError> {
        self.begin_wait(id, WaitKind::External, Vec::new(), timeout, now_ns)
    }
    pub(crate) fn wait_condition(
        &mut self,
        id: ThreadId,
        list: Arc<crate::synchronization::ThreadConditionList>,
        timeout: i64,
        now: &dyn Fn() -> u64,
    ) -> Result<bool, SchedulerError> {
        if self.thread(id)?.termination_requested {
            return Ok(false);
        }
        self.begin_registered_wait(
            id,
            Wait {
                objects: Vec::new(),
                kind: WaitKind::External,
                timer: None,
                condition_list: Some(list),
                _subscriptions: Vec::new(),
            },
            timeout,
            now,
        )?;
        Ok(true)
    }
    pub(crate) fn notify_condition(&mut self, list: &crate::synchronization::ThreadConditionList) {
        for id in list.take() {
            self.apply_foreign(id, |scheduler| {
                scheduler.complete_wait(id, Ok(()), -1).map(|_| ())
            });
        }
    }
    pub fn sleep(
        &mut self,
        id: ThreadId,
        timeout: i64,
        now_ns: &dyn Fn() -> u64,
    ) -> Result<(), SchedulerError> {
        if timeout <= 0 {
            return self.yield_thread(id, timeout).map_err(SchedulerError::from);
        }
        self.sleep_timeout(id, timeout, now_ns)
    }
    /// A thread sleep receives the adjusted timeout after the SVC has selected
    /// sleep rather than yield. A wrapped negative timeout waits indefinitely.
    pub fn sleep_timeout(
        &mut self,
        id: ThreadId,
        timeout: i64,
        now_ns: &dyn Fn() -> u64,
    ) -> Result<(), SchedulerError> {
        self.check_terminating(id)?;
        self.begin_wait(id, WaitKind::Sleep, Vec::new(), timeout, now_ns)
    }
    pub(crate) fn begin_wait(
        &mut self,
        id: ThreadId,
        kind: WaitKind,
        objects: Vec<Arc<SyncObject>>,
        timeout: i64,
        now_ns: &dyn Fn() -> u64,
    ) -> Result<(), SchedulerError> {
        let subscriptions = objects
            .iter()
            .map(|source| source.subscribe_wait(self, id))
            .collect();
        self.begin_registered_wait(
            id,
            Wait {
                objects,
                kind,
                timer: None,
                condition_list: None,
                _subscriptions: subscriptions,
            },
            timeout,
            now_ns,
        )
    }

    fn begin_registered_wait(
        &mut self,
        id: ThreadId,
        wait: Wait,
        timeout: i64,
        now_ns: &dyn Fn() -> u64,
    ) -> Result<(), SchedulerError> {
        let before = self.runnable(id);
        let t = self.thread_mut(id)?;
        t.status = ThreadStatus::Waiting;
        t.completion = None;
        t.wait = Some(wait);
        self.touch(id);
        if before {
            self.remove_running_queues(id, self.thread(id)?.dynamic_priority)?;
            self.thread_reselection_requested = true;
        }
        if let Some(list) = &self.thread(id)?.wait.as_ref().unwrap().condition_list {
            list.insert(id);
        }
        if timeout > 0 {
            let deadline = if let Some(driver) = &self.timer_driver {
                driver.deadline(timeout).map_err(|error| {
                    SchedulerError::ClockFailure(error.raw_os_error().unwrap_or(0))
                })?
            } else {
                now_ns().saturating_add(timeout as u64).min(i64::MAX as u64)
            };
            let timer = self.timers.schedule(deadline, id);
            self.thread_mut(id)?.wait.as_mut().unwrap().timer = Some(timer);
        }
        self.arm_timer();
        Ok(())
    }

    pub fn complete_wait(
        &mut self,
        id: ThreadId,
        result: Result<(), KernelError>,
        index: i32,
    ) -> Result<bool, SchedulerError> {
        let Some(wait) = self.thread_mut(id)?.wait.take() else {
            // Address, condition and mutex callbacks can reach a thread that
            // timed out but has not yet resumed its kernel operation.
            let t = self.thread_mut(id)?;
            if t.completed_wait.is_some() {
                t.completion = Some(WaitCompletion { result, index });
            }
            return Ok(false);
        };
        if let Some(timer) = wait.timer {
            self.timers.cancel(timer);
        }
        if let Some(list) = &wait.condition_list {
            list.remove(id);
        }
        let t = self.thread_mut(id)?;
        t.completed_wait = Some(wait);
        t.completion = Some(WaitCompletion { result, index });
        t.status = ThreadStatus::Runnable;
        self.touch(id);
        self.enqueue(id, false)?;
        self.thread_reselection_requested = true;
        self.arm_timer();
        Ok(true)
    }
    pub fn take_completion(
        &mut self,
        id: ThreadId,
    ) -> Result<Option<WaitCompletion>, SchedulerError> {
        let thread = self.thread(id)?;
        if thread.status == ThreadStatus::Waiting {
            return Ok(None);
        }
        if let Some(kind) = thread.completed_wait.as_ref().map(|wait| wait.kind) {
            let process_id = thread.process_id;
            self.detach_mutex_waiter(id)?;
            let list = match kind {
                WaitKind::Condition(address) => self.conditions.get_mut(&(process_id, address)),
                WaitKind::Address(address) => self.addresses.get_mut(&(process_id, address)),
                _ => None,
            };
            if let Some(list) = list {
                list.retain(|other| *other != id);
            }
            self.thread_mut(id)?.completed_wait = None;
        }
        Ok(self.thread_mut(id)?.completion.take())
    }
    /// Wake each paused thread on this source while the critical section owns
    /// both readiness and waiter state. Duplicate nodes keep their list order.
    pub(crate) fn signal_object(&mut self, object: &SyncObject) {
        self.signal_object_result(object, Ok(()));
    }
    pub(crate) fn signal_object_result(
        &mut self,
        object: &SyncObject,
        result: Result<(), KernelError>,
    ) {
        if !object.is_signaled_in(self) {
            return;
        }
        self.signal_waiters(object.source(), result);
    }
    pub(crate) fn signal_waiters(
        &mut self,
        source: &crate::synchronization::SourceState,
        result: Result<(), KernelError>,
    ) {
        assert!(self.owns_source(source), "foreign synchronization source");
        source.with_waiters(|waiters| {
            for &id in waiters {
                let index = self
                    .threads
                    .get(&id)
                    .and_then(|thread| thread.wait.as_ref())
                    .and_then(|wait| {
                        wait.objects
                            .iter()
                            .rposition(|object| std::ptr::eq(object.source(), source))
                    });
                if let Some(index) = index {
                    self.apply_foreign(id, |scheduler| {
                        scheduler
                            .complete_wait(id, result, index as i32)
                            .map(|_| ())
                    });
                }
            }
        });
    }
    pub fn signal<T: crate::synchronization::WaitSource + ?Sized>(
        &mut self,
        object: &Arc<T>,
    ) -> Result<(), SchedulerError> {
        object.signal(self);
        self.take_any_fault()
    }
    pub fn advance_to(&mut self, now_ns: u64) -> Result<(), SchedulerError> {
        self.wake.advance_time(now_ns);
        let mut first = None;
        self.expire(now_ns, &mut |_, _, error| {
            first = Some(error);
            false
        });
        first.map_or(Ok(()), Err)
    }
    /// Rotates the preemption queues when due and completes due timers. A
    /// completion fault goes to `fault`, which decides whether to continue.
    fn expire(
        &mut self,
        now_ns: u64,
        fault: &mut dyn FnMut(&mut Self, ThreadId, SchedulerError) -> bool,
    ) {
        self.now = self.now.max(now_ns);
        if self.wake.consume_preemption(self.now) {
            // Wait completion may rearm the timer while this expiry is running.
            // Do not publish the old, already-due preemption deadline again.
            self.preemption_pending = true;
            self.preempt();
        }
        while let Some(id) = self.timers.pop_due(self.now) {
            let result = if let Some(completion) = self.threads.get(&id).and_then(|t| t.completion)
            {
                completion.result
            } else if self
                .threads
                .get(&id)
                .and_then(|t| t.wait.as_ref())
                .is_some_and(|w| w.kind == WaitKind::Sleep)
            {
                Ok(())
            } else {
                Err(KernelError::TimedOut)
            };
            if let Err(error) = self.complete_wait(id, result, -1)
                && !fault(self, id, error)
            {
                break;
            }
        }
        if !self.wake.is_bound() && self.preemption_pending {
            let now = self.take_preemption_rearm().unwrap();
            self.wake.arm_after_preemption(self.next_deadline(), now);
        } else {
            self.arm_timer();
        }
    }
    pub(crate) fn take_preemption_rearm(&mut self) -> Option<u64> {
        if self.preemption_pending {
            self.preemption_pending = false;
            Some(self.now)
        } else {
            None
        }
    }
    pub fn next_deadline(&self) -> Option<u64> {
        self.timers.next_deadline()
    }
    pub fn cancel_synchronization(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        if self
            .thread(id)?
            .wait
            .as_ref()
            .is_some_and(|w| w.kind == WaitKind::Objects)
        {
            self.complete_wait(id, Err(KernelError::Cancelled), -1)?;
        } else {
            self.thread_mut(id)?.cancel_pending = true;
        }
        self.thread(id)?.control.request_interrupt();
        Ok(())
    }
    pub fn request_termination(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        self.request_termination_from(id, None)
    }
    pub fn request_termination_from(
        &mut self,
        id: ThreadId,
        current: Option<ThreadId>,
    ) -> Result<(), SchedulerError> {
        if self.thread(id)?.termination_requested {
            return Ok(());
        }
        let initialized = self.thread(id)?.status == ThreadStatus::Initialized;
        let before = self.runnable(id);
        {
            let t = self.thread_mut(id)?;
            t.termination_requested = true;
            if let Some(flag) = &t.termination_flag {
                flag.store(true, Ordering::Release);
            }
            t.set_pause(0);
            t.control.request_interrupt();
        }
        if initialized {
            self.thread_mut(id)?.status = ThreadStatus::Exited;
        } else {
            self.adjust_pause(id, before)?;
            if self.thread(id)?.base_priority >= 16 {
                self.set_priority(id, 15, current)?;
            }
            self.complete_wait(id, Err(KernelError::ThreadTerminating), -1)?;
        }
        self.touch(id);
        Ok(())
    }
    pub fn exit(&mut self, id: ThreadId) -> Result<(), SchedulerError> {
        self.complete_wait(id, Err(KernelError::ThreadTerminating), -1)?;
        self.take_completion(id)?;
        let before = self.runnable(id);
        let t = self.thread_mut(id)?;
        t.status = ThreadStatus::Exited;
        t.set_pause(0);
        t.effective_pause = 0;
        t.pause_permission = 0;
        t.termination_requested = true;
        if let Some(flag) = &t.termination_flag {
            flag.store(true, Ordering::Release);
        }
        if before {
            self.remove_running_queues(id, self.thread(id)?.dynamic_priority)?;
            self.thread_reselection_requested = true;
        }
        self.thread(id)?.control.stop();
        self.wake.remove(id);
        self.touch(id);
        Ok(())
    }
}

#[cfg(test)]
mod wake_tests {
    use super::*;

    fn add(scheduler: &mut Scheduler, id: u64, core: usize) -> ThreadId {
        let id = ThreadId(id);
        scheduler
            .register(id, 0x51, 10, core, Arc::new(ExecutionControl::default()))
            .unwrap();
        scheduler.start(id).unwrap();
        id
    }

    #[test]
    fn foreign_cancel_and_termination_wait_for_transaction() {
        for terminate in [false, true] {
            let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            ));
            let id = add(&mut scheduler, 1, 0);
            let lock = crate::SchedulerLock::new(scheduler);
            let wake = lock.wake().clone();
            let guard = lock.lock().unwrap();
            let (entered, entering) = std::sync::mpsc::sync_channel(0);
            let (returned, result) = std::sync::mpsc::sync_channel(0);
            let worker = std::thread::spawn(move || {
                entered.send(()).unwrap();
                if terminate {
                    wake.request_termination(id);
                } else {
                    wake.cancel_synchronization(id);
                }
                returned.send(()).unwrap();
            });
            entering
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap();
            let before_release = result.recv_timeout(std::time::Duration::from_millis(20));
            let unchanged = !guard.thread(id).unwrap().cancel_pending
                && !guard.thread(id).unwrap().termination_requested;
            drop(guard);
            let after_release = result.recv_timeout(std::time::Duration::from_secs(2));
            worker.join().unwrap();
            assert!(unchanged);
            assert!(matches!(
                before_release,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout)
            ));
            after_release.unwrap();
            let scheduler = lock.lock().unwrap();
            let thread = scheduler.thread(id).unwrap();
            assert_eq!(thread.cancel_pending, !terminate);
            assert_eq!(thread.termination_requested, terminate);
        }
    }

    #[test]
    fn next_quantum_preserves_time_spent_in_the_critical_section() {
        let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ));
        scheduler.wake.start_preemption(0);
        for id in [ThreadId(1), ThreadId(2)] {
            scheduler
                .register(id, 0x51, 59, 0, Arc::new(ExecutionControl::default()))
                .unwrap();
            scheduler.start(id).unwrap();
        }
        let lock = crate::SchedulerLock::new(scheduler);
        let finished;
        {
            let mut scheduler = lock.lock().unwrap();
            scheduler.advance_to(0).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(20));
            finished = scheduler.elapsed_ns();
        }
        assert_eq!(lock.lock().unwrap().selected(0), Some(ThreadId(2)));
        lock.lock()
            .unwrap()
            .advance_to(finished + ROUND_ROBIN_QUANTUM_NS - 1)
            .unwrap();
        assert_eq!(
            lock.lock().unwrap().selected(0),
            Some(ThreadId(2)),
            "critical-section work must not shorten the next quantum"
        );
        assert_future_quanta(&lock);
    }

    fn assert_future_quanta(lock: &crate::SchedulerLock) {
        for selected in [ThreadId(1), ThreadId(2)] {
            let (deadline, before) = {
                let scheduler = lock.lock().unwrap();
                let deadline = scheduler
                    .wake
                    .preemption_deadline()
                    .expect("rotation must rearm the next quantum");
                (deadline, scheduler.selected(0))
            };
            lock.lock().unwrap().advance_to(deadline - 1).unwrap();
            assert_eq!(lock.lock().unwrap().selected(0), before);
            lock.lock().unwrap().advance_to(deadline).unwrap();
            assert_eq!(
                lock.lock().unwrap().selected(0),
                Some(selected),
                "a rearmed quantum must rotate at its deadline"
            );
        }
    }

    #[test]
    fn next_quantum_starts_after_expiry_work_finishes() {
        let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ));
        scheduler.wake.start_preemption(0);
        scheduler.timers.schedule(0, ThreadId(99));
        let mut finished = None;
        scheduler.expire(0, &mut |scheduler, _, _| {
            // Fault handling is scheduler work too; exceed a whole quantum.
            std::thread::sleep(std::time::Duration::from_millis(20));
            finished = Some(scheduler.elapsed_ns());
            true
        });
        assert!(
            scheduler.wake.preemption_deadline().unwrap()
                >= finished.unwrap() + ROUND_ROBIN_QUANTUM_NS
        );
    }
}

#[cfg(test)]
mod context_tests {
    use super::*;

    fn account_switch(scheduler: &mut Scheduler, core: usize, next: Option<ThreadId>, now: u64) {
        scheduler.now = scheduler.now.max(now);
        scheduler.cores[core]
            .owner
            .lock()
            .unwrap()
            .switch_to(next.map(|id| scheduler.core_thread(id)), &|| now);
    }

    fn registered(scheduler: &mut Scheduler, id: u64, priority: u8) -> ThreadId {
        let id = ThreadId(id);
        scheduler
            .register(id, 0x51, priority, 0, Arc::new(ExecutionControl::default()))
            .unwrap();
        scheduler.start(id).unwrap();
        id
    }

    #[test]
    fn handoff_accounting_separates_guest_time_from_idle_intervals() {
        let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ));
        let first = registered(&mut scheduler, 1, 10);
        let second = registered(&mut scheduler, 2, 10);
        account_switch(&mut scheduler, 0, Some(first), 10);
        scheduler.cores[0]
            .owner
            .lock()
            .unwrap()
            .switch_to(Some(scheduler.core_thread(first)), &|| {
                panic!("unchanged owner does not account time")
            });
        scheduler.advance_to(20).unwrap();
        assert_eq!(scheduler.current(0), Some(first));
        assert_eq!(scheduler.last_context_switch_ns(0).unwrap(), 10);
        assert_eq!(scheduler.idle_time_ns(0).unwrap(), 10);
        account_switch(&mut scheduler, 0, None, 25);
        assert_eq!(
            scheduler
                .thread(first)
                .unwrap()
                .cpu_time_ns
                .load(Ordering::Relaxed),
            15
        );
        account_switch(&mut scheduler, 0, Some(second), 30);
        assert_eq!(scheduler.idle_time_ns(0).unwrap(), 15);
        account_switch(&mut scheduler, 0, None, 45);
        scheduler.advance_to(50).unwrap();
        assert_eq!(
            scheduler
                .thread(second)
                .unwrap()
                .cpu_time_ns
                .load(Ordering::Relaxed),
            15
        );
        assert_eq!(scheduler.current(0), None);
        assert_eq!(scheduler.idle_time_ns(0).unwrap(), 20);
    }

    #[test]
    fn selection_reports_only_changed_cores() {
        let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ));
        let id = ThreadId(1);
        scheduler
            .register(id, 0x51, 10, 2, Arc::new(ExecutionControl::default()))
            .unwrap();
        scheduler.start(id).unwrap();
        assert_eq!(scheduler.select_threads(), 1 << 2);
        scheduler.yield_thread(id, 0).unwrap();
        assert_eq!(scheduler.select_threads(), 0);
        scheduler.suspend(id, PauseReason::Thread).unwrap();
        assert_eq!(scheduler.select_threads(), 1 << 2);
    }

    #[test]
    fn activity_acknowledgement_requires_relinquished_context() {
        let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ));
        let id = registered(&mut scheduler, 1, 10);
        let context = scheduler.thread(id).unwrap().context.clone();
        assert!(context.make_ready());
        assert!(context.try_acquire());
        scheduler.set_activity(id, true).unwrap();
        assert!(!scheduler.activity_is_complete(id).unwrap());
        context.unlock();
        context.halt();
        assert!(scheduler.activity_is_complete(id).unwrap());
    }

    #[test]
    fn affinity_ack_requires_switching_off_disallowed_core() {
        let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ));
        let id = registered(&mut scheduler, 1, 10);
        let context = scheduler.thread(id).unwrap().context.clone();
        assert!(context.make_ready());
        assert!(context.try_acquire());
        context.current_core.store(0, Ordering::Release);
        account_switch(&mut scheduler, 0, Some(id), 0);
        scheduler.set_affinity(id, 1, 2).unwrap();
        assert!(!scheduler.affinity_is_complete(id).unwrap());
        context.unlock();
        context.halt();
        context.current_core.store(-1, Ordering::Release);
        account_switch(&mut scheduler, 0, None, 1);
        assert!(scheduler.affinity_is_complete(id).unwrap());
    }
}
