use super::SchedulerLock;
use crate::{ThreadId, runtime::current, thread::SchedulingContext};
use std::{
    cell::Cell,
    sync::{Arc, atomic::Ordering},
};

thread_local! {
    static DELIVERING: Cell<usize> = const { Cell::new(0) };
}

pub(super) struct IdleState {
    pub(super) active: bool,
    pub(super) signalled: bool,
}
impl SchedulerLock {
    pub(crate) fn notify_idle_cores(&self) {
        for core in 0..self.cores.len() {
            self.notify_idle(core);
        }
    }
    fn notify_idle(&self, core: usize) {
        let mut idle = self.idle[core].lock().unwrap();
        idle.signalled = true;
        if idle.active && idle.signalled {
            let next = self.pick_next(core);
            idle.signalled = false;
            if let Some((_, next)) = next {
                idle.active = false;
                next.event.set();
            }
        }
    }
    fn activate_idle(&self, core: usize) {
        let mut idle = self.idle[core].lock().unwrap();
        idle.active = true;
        if idle.signalled {
            let next = self.pick_next(core);
            idle.signalled = false;
            if let Some((_, next)) = next {
                idle.active = false;
                next.event.set();
            }
        }
    }
    fn pick_next(&self, core: usize) -> Option<(ThreadId, Arc<SchedulingContext>)> {
        let state = &self.cores[core];
        loop {
            state.needs_scheduling.store(false, Ordering::Release);
            let next = {
                // Retain and account the selected backing under one per-core
                // owner lock; replacement cannot reclaim a borrowed Arc.
                let mut owner = state.owner.lock().unwrap();
                let next = owner.selected.clone();
                let Some(next) = next else {
                    owner.switch_to(None, &|| self.wake.elapsed_ns());
                    return None;
                };
                if !next.context.try_acquire() {
                    return None;
                }
                owner.switch_to(Some(next.clone()), &|| self.wake.elapsed_ns());
                next.context
                    .current_core
                    .store(core as i32, Ordering::Release);
                (next.id, next.context)
            };
            if !state.needs_scheduling.load(Ordering::Acquire) {
                return Some(next);
            }
            next.1.unlock();
        }
    }
    fn notify_other_core(&self, core: usize) {
        let control = self.cores[core]
            .owner
            .lock()
            .unwrap()
            .current
            .as_ref()
            .map(|thread| thread.control.clone());
        if let Some(control) = control {
            control.request_interrupt();
        }
        self.notify_idle(core);
    }
    /// Interrupts or wakes each core in `scheduled_cores`.
    fn reschedule_other_cores(&self, scheduled_cores: u8) {
        for core in 0..self.cores.len() {
            if scheduled_cores & (1 << core) != 0 {
                self.notify_other_core(core);
            }
        }
    }
    /// Whether a leave of the critical section could stop the calling guest
    /// thread: a scheduler fault is recorded, a pause is requested for the
    /// thread, or its core has another selection. A later pause or selection
    /// interrupts the thread, as a later fault does the thread it names. A
    /// hosted thread is suspended at every leave.
    pub(crate) fn leave_may_switch(&self) -> bool {
        if self.wake.has_faults() {
            return true;
        }
        current::with_belonging(self, |caller| {
            let Some(caller) = caller else {
                return true;
            };
            let context = &caller.slot.identity.scheduling;
            let core = usize::try_from(context.current_core.load(Ordering::Acquire))
                .ok()
                .and_then(|core| self.cores.get(core));
            caller.slot.hosted.load(Ordering::Acquire)
                || context.pause_requested()
                || core.is_none_or(|core| core.needs_scheduling.load(Ordering::Acquire))
        })
    }
    /// Reschedules after a leave. A guest thread signals the other changed cores
    /// before it may switch on its own; any other caller signals every changed
    /// core. A hosted
    /// caller is suspended at every outer leave, even when no core changed.
    pub(super) fn enable_scheduling(&self, scheduled_cores: u8) {
        current::with_belonging(self, |caller| {
            let own_core = caller
                .filter(|caller| !caller.slot.hosted.load(Ordering::Acquire))
                .and_then(|caller| {
                    usize::try_from(
                        caller
                            .slot
                            .identity
                            .scheduling
                            .current_core
                            .load(Ordering::Acquire),
                    )
                    .ok()
                    .filter(|core| *core < self.cores.len())
                });
            let other_cores =
                own_core.map_or(scheduled_cores, |core| scheduled_cores & !(1 << core));
            self.reschedule_other_cores(other_cores);
            let Some(caller) = caller else {
                return;
            };
            // A leave nested in this thread's scheduling (a fault poll) leaves
            // the own core to the scheduling in progress.
            let address = self.address();
            if DELIVERING.get() == address || std::thread::panicking() {
                return;
            }
            struct DeliveryReset(usize);
            impl Drop for DeliveryReset {
                fn drop(&mut self) {
                    DELIVERING.set(self.0);
                }
            }
            let _delivery = DeliveryReset(DELIVERING.replace(address));
            self.schedule_current(caller);
        });
    }
    fn schedule_current(&self, caller: &current::CurrentThread) {
        let context = &caller.slot.identity.scheduling;
        if caller.slot.hosted.load(Ordering::Acquire) {
            caller.process.poll_scheduler_fault();
            if !caller.slot.identity.control.is_stopped()
                && !caller.process.execution_stopping()
                && caller.process.halt().is_none()
            {
                {
                    let _scheduler = self.scheduler.lock().unwrap();
                    if context.event.is_signaled() {
                        return;
                    }
                    context.halt();
                }
                caller.process.identity.event.notify();
                loop {
                    context.event.wait();
                    let _scheduler = self.scheduler.lock().unwrap();
                    // A pause can reset the event after the wait's fast path.
                    if context.event.is_signaled()
                        || caller.slot.identity.control.is_stopped()
                        || caller.process.execution_stopping()
                        || caller.process.halt().is_some()
                    {
                        context.resume();
                        break;
                    }
                }
            }
            return;
        }
        loop {
            caller.process.poll_scheduler_fault();
            let Ok(core) = usize::try_from(context.current_core.load(Ordering::Acquire)) else {
                return;
            };
            if core >= self.cores.len() || !context.is_owned() {
                return;
            }
            let state = &self.cores[core];
            if !state.needs_scheduling.swap(false, Ordering::AcqRel) {
                return;
            }
            let selected = state
                .owner
                .lock()
                .unwrap()
                .selected
                .as_ref()
                .map(|thread| thread.id);
            if selected == Some(caller.slot.identity.id) {
                return;
            }
            context.event.reset();
            context.unlock();
            context.halt();
            caller.process.identity.event.notify();
            self.notify_idle_cores();
            let next = self.pick_next(core);
            if let Some((_, next)) = next {
                next.event.set();
            } else {
                self.activate_idle(core);
            }
            if caller.slot.identity.control.is_stopped() {
                context.current_core.store(-1, Ordering::Release);
                return;
            }
            if caller.process.execution_stopping() {
                return;
            }
            context.event.wait();
            if caller.process.execution_stopping() {
                return;
            }
            context.resume();
        }
    }
}

#[cfg(test)]
mod tests {
    use jinnxd_cpu as cpu;
    mod raw_execution {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../jinnxd-cpu/tests/support/raw_execution.rs"
        ));
    }

    use super::*;
    use crate::{KernelError, Scheduler, ThreadStatus, UserMutex, WaitStart};
    use jinnxd_cpu::{
        dispatch::lifecycle::{
            CpuEngine, CpuOptions, ExecutionContext, ExecutionControl, ExecutionExit,
            ProcessArchitecture,
        },
        guest::SystemRegisters,
    };
    use jinnxd_memory::{GuestMemory, GuestMemoryError};
    use std::{
        collections::BTreeMap,
        sync::{Mutex, mpsc},
        time::Duration,
    };

    fn register(
        scheduler: &mut Scheduler,
        id: ThreadId,
        priority: u8,
        core: usize,
    ) -> (Arc<SchedulingContext>, Arc<ExecutionControl>) {
        let context = Arc::new(SchedulingContext::default());
        let control = Arc::new(ExecutionControl::default());
        scheduler
            .register_context(id, 0x51, priority, core, control.clone(), context.clone())
            .unwrap();
        (context, control)
    }

    fn account_switch(scheduler: &mut Scheduler, core: usize, next: Option<ThreadId>, now: u64) {
        let mut owner = scheduler.cores[core].owner.lock().unwrap();
        let next = next.map(|id| {
            owner
                .selected
                .clone()
                .filter(|thread| thread.id == id)
                .expect("fixture switches to its actual selected backing")
        });
        owner.switch_to(next, &|| now);
    }

    fn observe_event(context: &Arc<SchedulingContext>) -> bool {
        let (send, receive) = mpsc::channel();
        let observed = context.clone();
        let observer = std::thread::spawn(move || {
            observed.event.wait();
            let _ = send.send(());
        });
        let received = receive.recv_timeout(Duration::from_secs(5)).is_ok();
        context.event.set();
        observer.join().unwrap();
        received
    }

    #[derive(Default)]
    struct Words {
        values: Mutex<BTreeMap<u64, u32>>,
    }
    impl Words {
        fn put(&self, address: u64, value: u32) {
            self.values.lock().unwrap().insert(address, value);
        }
    }
    impl GuestMemory for Words {
        fn read(&self, address: u64, out: &mut [u8]) -> Result<(), GuestMemoryError> {
            let value = self
                .values
                .lock()
                .unwrap()
                .get(&address)
                .copied()
                .ok_or(GuestMemoryError::UnsupportedAccess)?;
            if out.len() != 4 {
                return Err(GuestMemoryError::UnsupportedAccess);
            }
            out.copy_from_slice(&value.to_le_bytes());
            Ok(())
        }
        fn write(&self, address: u64, input: &[u8]) -> Result<(), GuestMemoryError> {
            let mut values = self.values.lock().unwrap();
            let value = values
                .get_mut(&address)
                .ok_or(GuestMemoryError::UnsupportedAccess)?;
            *value = u32::from_le_bytes(
                input
                    .try_into()
                    .map_err(|_| GuestMemoryError::UnsupportedAccess)?,
            );
            Ok(())
        }
        fn fetch_word(&self, address: u64) -> Result<u32, GuestMemoryError> {
            self.atomic_read(address, 4).map(|v| v as u32)
        }
        fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
            if bytes != 4 {
                return Err(GuestMemoryError::UnsupportedAccess);
            }
            self.values
                .lock()
                .unwrap()
                .get(&address)
                .copied()
                .map(u128::from)
                .ok_or(GuestMemoryError::UnsupportedAccess)
        }
        fn compare_exchange(
            &self,
            address: u64,
            bytes: u8,
            expected: u128,
            next: u128,
        ) -> Result<u128, GuestMemoryError> {
            if bytes != 4 {
                return Err(GuestMemoryError::UnsupportedAccess);
            }
            let mut values = self.values.lock().unwrap();
            let value = values
                .get_mut(&address)
                .ok_or(GuestMemoryError::UnsupportedAccess)?;
            let old = *value;
            if u128::from(old) == expected {
                *value = next as u32;
            }
            Ok(u128::from(old))
        }
    }

    #[test]
    fn both_idle_notification_orders_admit_the_available_context() {
        for notify_first in [false, true] {
            let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            ));
            let id = ThreadId(1);
            let (context, _) = register(&mut scheduler, id, 10, 1);
            scheduler.start(id).unwrap();
            scheduler.select_threads();
            let lock = SchedulerLock::new(scheduler);
            {
                let mut idle = lock.idle[1].lock().unwrap();
                idle.active = false;
                idle.signalled = false;
            }
            context.make_ready();
            if notify_first {
                lock.notify_idle(1);
                assert!(!context.is_owned());
                lock.activate_idle(1);
            } else {
                lock.activate_idle(1);
                assert!(!context.is_owned());
                lock.notify_idle(1);
            }
            assert!(observe_event(&context));
            assert_eq!(lock.lock().unwrap().current(1), Some(id));
            assert!(context.is_owned());
            context.unlock();
        }
    }

    #[test]
    fn an_owned_context_migrates_only_after_relinquishment() {
        let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ));
        let id = ThreadId(1);
        let (context, _) = register(&mut scheduler, id, 10, 0);
        context.make_ready();
        assert!(context.try_acquire());
        context.current_core.store(0, Ordering::Release);
        scheduler.start(id).unwrap();
        scheduler.select_threads();
        account_switch(&mut scheduler, 0, Some(id), 0);
        let lock = SchedulerLock::new(scheduler);
        lock.lock().unwrap().set_affinity(id, 1, 2).unwrap();
        assert!(lock.pick_next(1).is_none());
        assert!(!context.try_acquire());
        context.unlock();
        context.halt();
        lock.notify_idle_cores();
        assert_eq!(lock.lock().unwrap().current(1), Some(id));
        assert_eq!(context.current_core.load(Ordering::Acquire), 1);
        assert!(context.is_owned());
        context.unlock();
    }

    #[test]
    fn foreign_signal_admits_waiter_without_other_context_interrupt() {
        let engine = CpuEngine::native(
            Arc::new(Words::default()),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let lock = SchedulerLock::new(Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        )));
        let (readable, writable) = crate::event_pair(lock.wake());
        let (waiter, other) = (ThreadId(1), ThreadId(2));
        let (waiting_context, other_context, control) = {
            let mut scheduler = lock.lock().unwrap();
            let (waiting, _) = register(&mut scheduler, waiter, 10, 3);
            let (other_context, control) = register(&mut scheduler, other, 10, 0);
            other_context.make_ready();
            scheduler.start(other).unwrap();
            scheduler.start(waiter).unwrap();
            assert_eq!(
                scheduler
                    .wait_any(waiter, vec![readable.wait_source()], -1, &|| 0)
                    .unwrap(),
                WaitStart::Pending
            );
            (waiting, other_context, control)
        };
        let mut cpu = ExecutionContext::with_control(control, Default::default());
        assert!(matches!(
            engine.run(&mut cpu, 1, SystemRegisters::default()).exit,
            ExecutionExit::Fetch { .. }
        ));
        waiting_context.make_ready();
        std::thread::spawn(move || writable.signal())
            .join()
            .unwrap();
        assert!(observe_event(&waiting_context));
        let mut scheduler = lock.lock().unwrap();
        assert_eq!(
            (scheduler.current(0), scheduler.current(3)),
            (Some(other), Some(waiter))
        );
        assert_eq!(
            scheduler.take_completion(waiter).unwrap().unwrap().result,
            Ok(())
        );
        drop(scheduler);
        assert!(matches!(
            engine.run(&mut cpu, 1, SystemRegisters::default()).exit,
            ExecutionExit::Fetch { .. }
        ));
        waiting_context.unlock();
        other_context.unlock();
    }

    #[test]
    fn timer_expiry_admits_and_signals_the_waiting_context() {
        let lock = SchedulerLock::new(
            Scheduler::realtime(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            ))
            .unwrap(),
        );
        let id = ThreadId(1);
        let context = {
            let mut scheduler = lock.lock().unwrap();
            let (context, _) = register(&mut scheduler, id, 10, 1);
            scheduler.start(id).unwrap();
            let now = scheduler.elapsed_ns();
            scheduler.sleep(id, 50_000_000, &|| now).unwrap();
            context.make_ready();
            context
        };
        let notified = observe_event(&context);
        let mut scheduler = lock.lock().unwrap();
        let current = scheduler.current(1);
        let completed = scheduler.take_completion(id).unwrap();
        drop(scheduler);
        if context.is_owned() {
            context.unlock();
        }
        drop(lock);
        assert!(notified, "timer did not signal the actual scheduling event");
        assert_eq!(current, Some(id));
        assert_eq!(completed.unwrap().result, Ok(()));
    }

    #[test]
    fn faulted_publication_allows_other_process_context_admission() {
        let lock = SchedulerLock::new(Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        )));
        let (bad_event, bad_signal) = crate::event_pair(lock.wake());
        let (other_event, other_signal) = crate::event_pair(lock.wake());
        let (bad, other) = (ThreadId(1), ThreadId(2));
        let context = {
            let mut scheduler = lock.lock().unwrap();
            register(&mut scheduler, bad, 20, 0);
            let context = Arc::new(SchedulingContext::default());
            scheduler
                .register_context(
                    other,
                    0x52,
                    20,
                    1,
                    Arc::new(ExecutionControl::default()),
                    context.clone(),
                )
                .unwrap();
            for (id, event) in [(bad, &bad_event), (other, &other_event)] {
                scheduler.start(id).unwrap();
                assert_eq!(
                    scheduler
                        .wait_any(id, vec![event.wait_source()], -1, &|| 0)
                        .unwrap(),
                    WaitStart::Pending
                );
            }
            scheduler.set_priority(bad, -7, None).unwrap();
            context.make_ready();
            context
        };
        let first = std::thread::spawn(move || bad_signal.signal()).join();
        let second = std::thread::spawn(move || other_signal.signal()).join();
        let notified = observe_event(&context);
        let mut scheduler = lock.lock().unwrap();
        let current = scheduler.current(1);
        let completion = scheduler.take_completion(other).unwrap();
        let fault = scheduler.take_fault(0x51);
        drop(scheduler);
        if context.is_owned() {
            context.unlock();
        }
        first.unwrap();
        second.unwrap();
        assert!(notified);
        assert_eq!(current, Some(other));
        let completion = completion.unwrap();
        assert_eq!(completion.result, Ok(()));
        assert_eq!(completion.index, 0);
        assert!(matches!(
            fault,
            Err(crate::SchedulerError::PriorityIndex(-7))
        ));
    }

    #[test]
    fn thread_retirement_releases_mutex_waiters_before_relinquish() {
        let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ));
        let (owner, waiter) = (ThreadId(1), ThreadId(2));
        let (context, _) = register(&mut scheduler, owner, 30, 0);
        register(&mut scheduler, waiter, 10, 0);
        scheduler.start(owner).unwrap();
        scheduler.start(waiter).unwrap();
        let words = Words::default();
        words.put(0x1000, 11 | 0x4000_0000);
        scheduler
            .arbitrate_lock(
                waiter,
                Some(owner),
                11,
                UserMutex {
                    address: 0x1000,
                    handle: 22,
                },
                &words,
                &|| 0,
            )
            .unwrap();
        scheduler.select_threads();
        context.make_ready();
        assert!(context.try_acquire());
        account_switch(&mut scheduler, 0, Some(owner), 10);
        scheduler.exit(owner).unwrap();
        scheduler.retire(owner).unwrap();
        assert_eq!(
            scheduler.take_completion(waiter).unwrap().unwrap().result,
            Err(KernelError::InvalidState)
        );
        scheduler.select_threads();
        assert_eq!(scheduler.selected(0), Some(waiter));
        assert_eq!(
            scheduler.thread(owner).unwrap().status,
            ThreadStatus::Exited
        );
        assert!(!context.try_acquire());
        context.unlock();
        context.halt();
        account_switch(&mut scheduler, 0, None, 20);
        scheduler.unregister(owner).unwrap();
        assert!(matches!(
            scheduler.thread(owner),
            Err(KernelError::InvalidHandle)
        ));
    }

    #[test]
    fn realtime_preemption_interrupts_current_control_without_timer() {
        let words = Arc::new(Words::default());
        words.put(0, 0x14000000);
        let engine = CpuEngine::native(
            words.clone(),
            ProcessArchitecture::Aarch64,
            CpuOptions {
                workers: 0,
                ..Default::default()
            },
        )
        .unwrap();
        let lock = SchedulerLock::new(
            Scheduler::realtime(crate::GuestPlatform::for_target(
                jinnxd_content::GuestTarget::Nx1,
            ))
            .unwrap(),
        );
        let (first, second) = (ThreadId(1), ThreadId(2));
        let (context, control) = {
            let mut scheduler = lock.lock().unwrap();
            let (context, control) = register(&mut scheduler, first, 59, 0);
            context.make_ready();
            scheduler.start(first).unwrap();
            (context, control)
        };
        assert_eq!(lock.lock().unwrap().current(0), Some(first));
        {
            let mut scheduler = lock.lock().unwrap();
            register(&mut scheduler, second, 59, 0);
            scheduler.start(second).unwrap();
        }
        let (send, receive) = mpsc::channel();
        let cpu_control = control.clone();
        let worker = std::thread::spawn(move || {
            let mut cpu = ExecutionContext::with_control(cpu_control, Default::default());
            let exit =
                raw_execution::run_native(&engine, &mut cpu, &*words, &SystemRegisters::default());
            let _ = send.send(exit);
        });
        let exit = receive.recv_timeout(Duration::from_secs(5));
        control.request_interrupt();
        worker.join().unwrap();
        let mut scheduler = lock.lock().unwrap();
        let actual = scheduler.current(0);
        scheduler
            .suspend(first, crate::PauseReason::Thread)
            .unwrap();
        scheduler
            .suspend(second, crate::PauseReason::Thread)
            .unwrap();
        drop(scheduler);
        if context.is_owned() {
            context.unlock();
        }
        assert!(matches!(exit, Ok(ExecutionExit::Interrupted)));
        assert_eq!(actual, Some(first));
    }
}
