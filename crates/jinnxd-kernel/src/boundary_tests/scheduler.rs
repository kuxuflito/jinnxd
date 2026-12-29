use crate::{
    ArbitrationType, KernelError, PauseReason, Scheduler, SchedulerError, SchedulerLock,
    SyncObject, ThreadId, ThreadStatus, WaitStart, arbitration::SignalType,
};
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
    sync::{Arc, Mutex},
};

#[test]
fn inactive_negative_priority_faults_on_queue_entry() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = ThreadId(1);
    scheduler
        .register(id, 0x51, 10, 0, Arc::new(ExecutionControl::default()))
        .unwrap();
    scheduler.set_priority(id, -7, None).unwrap();
    assert_eq!(scheduler.thread(id).unwrap().dynamic_priority, -7);
    assert_eq!(
        scheduler.start(id),
        Err(crate::SchedulerError::PriorityIndex(-7))
    );
    assert_eq!(scheduler.thread(id).unwrap().status, ThreadStatus::Runnable);
    assert_eq!(selected_at_leave(&mut scheduler, 0), None);

    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = add(&mut scheduler, 2, 10, 0);
    scheduler.set_activity(id, true).unwrap();
    scheduler.set_priority(id, -3, None).unwrap();
    assert_eq!(
        scheduler.set_activity(id, false),
        Err(crate::SchedulerError::PriorityIndex(-3))
    );
    assert_eq!(scheduler.thread(id).unwrap().base_priority, -3);
}

#[test]
fn invalid_queue_priority_recovers_with_valid_priority() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = add(&mut scheduler, 1, 10, 0);
    scheduler.set_priority(id, i32::MAX, Some(id)).unwrap();
    assert_eq!(scheduler.thread(id).unwrap().dynamic_priority, i32::MAX);
    assert_eq!(selected_at_leave(&mut scheduler, 0), None);
    scheduler.set_priority(id, 10, Some(id)).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(id));
    assert_eq!(
        scheduler.set_priority(id, -1, Some(id)),
        Err(crate::SchedulerError::PriorityIndex(-1))
    );
    assert_eq!(scheduler.thread(id).unwrap().dynamic_priority, -1);
}

/// The selection the leave of the scheduler transaction makes.
fn selected_at_leave(scheduler: &mut Scheduler, core: usize) -> Option<ThreadId> {
    scheduler.select_threads();
    scheduler.selected(core)
}

fn add(scheduler: &mut Scheduler, id: u64, priority: u8, core: usize) -> ThreadId {
    let id = ThreadId(id);
    scheduler
        .register(
            id,
            0x51,
            priority,
            core,
            Arc::new(ExecutionControl::default()),
        )
        .unwrap();
    scheduler.start(id).unwrap();
    id
}

#[test]
fn foreign_signal_without_waiter_keeps_guest_running() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = ThreadId(1);
    let control = Arc::new(ExecutionControl::default());
    scheduler
        .register(id, 0x51, 10, 0, control.clone())
        .unwrap();
    scheduler.start(id).unwrap();
    let engine = CpuEngine::native(
        Arc::new(Words::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..CpuOptions::default()
        },
    )
    .unwrap();
    let mut context = ExecutionContext::with_control(control, Default::default());
    assert!(matches!(
        engine.run(&mut context, 1, SystemRegisters::default()).exit,
        ExecutionExit::Fetch { .. }
    ));
    let source = SyncObject::new(&scheduler.wake_handle(), false);
    scheduler.signal(&source).unwrap();
    scheduler.poll().unwrap();
    assert!(source.is_signaled_in(&scheduler));
    // Only a changed selection interrupts a core's running thread.
    assert!(matches!(
        engine.run(&mut context, 1, SystemRegisters::default()).exit,
        ExecutionExit::Fetch { .. }
    ));
}

#[test]
fn selection_change_preserves_other_cores_and_unchanged_fifo() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = ThreadId(1);
    scheduler
        .register(id, 0x51, 10, 2, Arc::new(ExecutionControl::default()))
        .unwrap();
    scheduler.start(id).unwrap();
    scheduler.select_threads();
    assert_eq!(
        (0..4)
            .map(|core| scheduler.selected(core))
            .collect::<Vec<_>>(),
        [None, None, Some(id), None]
    );
    scheduler.yield_thread(id, 0).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 2), Some(id));
    scheduler.suspend(id, PauseReason::Thread).unwrap();
    assert!((0..4).all(|core| selected_at_leave(&mut scheduler, core).is_none()));
}

#[test]
fn foreign_signal_completes_wait_and_reselects_without_poll() {
    let lock = SchedulerLock::new(Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    )));
    let (readable, writable) = crate::event_pair(&lock.wake_handle());
    let id = ThreadId(1);
    let other = ThreadId(2);
    {
        let mut scheduler = lock.lock().unwrap();
        for (id, core) in [(id, 3), (other, 0)] {
            scheduler
                .register(id, 0x51, 10, core, Arc::new(ExecutionControl::default()))
                .unwrap();
            scheduler.start(id).unwrap();
        }
        assert_eq!(
            scheduler
                .wait_any(id, vec![readable.wait_source()], -1, &|| 0)
                .unwrap(),
            WaitStart::Pending
        );
        assert_eq!(scheduler.selected(3), None);
    }
    std::thread::spawn(move || writable.signal())
        .join()
        .unwrap();
    let mut scheduler = lock.lock().unwrap();
    assert_eq!(scheduler.selected(3), Some(id));
    assert_eq!(scheduler.selected(0), Some(other));
    assert_eq!(scheduler.take_completion(id).unwrap().unwrap().index, 0);
}

#[test]
fn foreign_signal_completes_wait_and_unsubscribes() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = ThreadId(1);
    let control = Arc::new(ExecutionControl::default());
    scheduler
        .register(id, 0x51, 10, 0, control.clone())
        .unwrap();
    scheduler.start(id).unwrap();
    let engine = CpuEngine::native(
        Arc::new(Words::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = ExecutionContext::with_control(control, Default::default());
    let (readable, writable) = crate::event_pair(&scheduler.wake_handle());
    scheduler
        .wait_any(id, vec![readable.wait_source()], -1, &|| 0)
        .unwrap();
    scheduler.poll().unwrap();
    assert!(matches!(
        engine.run(&mut context, 1, SystemRegisters::default()).exit,
        ExecutionExit::Fetch { .. }
    ));
    let lock = SchedulerLock::new(scheduler);
    std::thread::spawn(move || writable.signal())
        .join()
        .unwrap();
    // The waiting context is not running; the signal does not interrupt it.
    assert!(matches!(
        engine.run(&mut context, 1, SystemRegisters::default()).exit,
        ExecutionExit::Fetch { .. }
    ));
    let mut scheduler = lock.lock().unwrap();
    scheduler.poll().unwrap();
    assert_eq!(
        scheduler.take_completion(id).unwrap().unwrap().result,
        Ok(())
    );
    drop(scheduler);
    readable.clear();
    lock.lock()
        .unwrap()
        .signal(&readable.wait_source())
        .unwrap();
    assert!(matches!(
        engine.run(&mut context, 1, SystemRegisters::default()).exit,
        ExecutionExit::Fetch { .. }
    ));
}

#[test]
fn signal_then_clear_keeps_completion_and_registration_order() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let later_id = add(&mut scheduler, 20, 10, 0);
    let earlier_id = add(&mut scheduler, 1, 10, 0);
    let (readable, writable) = crate::event_pair(&scheduler.wake_handle());
    scheduler
        .wait_any(later_id, vec![readable.wait_source()], -1, &|| 0)
        .unwrap();
    scheduler
        .wait_any(earlier_id, vec![readable.wait_source()], -1, &|| 0)
        .unwrap();
    let _writable = writable;
    scheduler.signal(&readable.wait_source()).unwrap();
    readable.clear_in(&scheduler);
    scheduler.poll().unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(later_id));
    for id in [later_id, earlier_id] {
        assert_eq!(
            scheduler.take_completion(id).unwrap().unwrap().result,
            Ok(())
        );
    }
    assert!(!readable.wait_source().is_signaled_in(&scheduler));
}

#[test]
fn foreign_signal_and_cancel_commit_in_publication_order() {
    for signal_first in [false, true] {
        let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ));
        let id = add(&mut scheduler, 1, 10, 0);
        let (readable, writable) = crate::event_pair(&scheduler.wake_handle());
        scheduler
            .wait_any(id, vec![readable.wait_source()], -1, &|| 0)
            .unwrap();
        let lock = crate::SchedulerLock::new(scheduler);
        let wake = lock.lock().unwrap().wake_handle();
        if signal_first {
            writable.signal();
            wake.cancel_synchronization(id);
        } else {
            wake.cancel_synchronization(id);
            writable.signal();
        }
        readable.clear();
        let mut scheduler = lock.lock().unwrap();
        scheduler.poll().unwrap();
        assert_eq!(
            scheduler.take_completion(id).unwrap().unwrap().result,
            if signal_first {
                Ok(())
            } else {
                Err(KernelError::Cancelled)
            }
        );
        assert_eq!(
            scheduler.wait_any(id, vec![], -1, &|| 0).unwrap(),
            if signal_first {
                ready(Err(KernelError::Cancelled), 0)
            } else {
                WaitStart::Pending
            }
        );
    }
}

fn ready(result: Result<(), KernelError>, index: i32) -> WaitStart {
    WaitStart::Ready(crate::WaitCompletion { result, index })
}

#[test]
fn priority_fifo_yield_and_pause_keep_guest_order() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let first = add(&mut scheduler, 1, 10, 0);
    let second = add(&mut scheduler, 2, 10, 0);
    let urgent = add(&mut scheduler, 3, 5, 0);
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(urgent));
    scheduler.suspend(urgent, PauseReason::Process).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
    scheduler.yield_thread(first, 0).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(second));
    scheduler.suspend(second, PauseReason::Thread).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
    scheduler.resume(second, PauseReason::Thread).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
    scheduler.resume(first, PauseReason::Thread).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
    scheduler.resume(urgent, PauseReason::Process).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(urgent));
    scheduler.set_priority(first, 3, Some(first)).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
}

#[test]
fn a_transaction_balances_an_idle_core_only_at_its_leave() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let waiter = add(&mut scheduler, 1, 10, 0);
    let first = add(&mut scheduler, 2, 10, 1);
    let suggested = add(&mut scheduler, 3, 10, 1);
    scheduler.set_affinity(suggested, 1, 0b11).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(waiter));
    assert_eq!(scheduler.selected(1), Some(first));
    // Core 0 is idle only between the wait and its completion.
    scheduler.sleep(waiter, 10, &|| 0).unwrap();
    scheduler.complete_wait(waiter, Ok(()), -1).unwrap();
    assert_eq!(scheduler.select_threads(), 0);
    assert_eq!(scheduler.thread(suggested).unwrap().active_core, 1);
}

#[test]
fn load_balancing_uses_suggestion_and_keeps_kernel_priority() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let first = add(&mut scheduler, 1, 10, 0);
    let second = add(&mut scheduler, 2, 20, 0);
    scheduler.set_affinity(second, -1, 3).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
    assert_eq!(selected_at_leave(&mut scheduler, 1), Some(second));
    let kernel = add(&mut scheduler, 3, 1, 2);
    scheduler.set_affinity(kernel, -1, 12).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 2), Some(kernel));
    assert_eq!(selected_at_leave(&mut scheduler, 3), None);
}

#[test]
fn round_robin_rotates_only_the_preemption_priorities() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let normal = add(&mut scheduler, 1, 20, 0);
    add(&mut scheduler, 2, 20, 0);
    let first = add(&mut scheduler, 3, 59, 1);
    let second = add(&mut scheduler, 4, 59, 1);
    let last_first = add(&mut scheduler, 5, 63, 3);
    let last_second = add(&mut scheduler, 6, 63, 3);
    scheduler.preempt();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(normal));
    assert_ne!(first, second);
    assert_eq!(selected_at_leave(&mut scheduler, 1), Some(second));
    assert_ne!(last_first, last_second);
    assert_eq!(selected_at_leave(&mut scheduler, 3), Some(last_second));
}

#[test]
fn signaled_check_precedes_timeout_termination_and_cancel_latch() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = add(&mut scheduler, 1, 10, 0);
    let source = SyncObject::new(&scheduler.wake_handle(), true);
    scheduler.cancel_synchronization(id).unwrap();
    assert_eq!(
        scheduler
            .wait_any(id, vec![source.clone()], 0, &|| panic!(
                "completed wait has no deadline"
            ))
            .unwrap(),
        ready(Ok(()), 0)
    );
    source.clear_in(&scheduler);
    assert_eq!(
        scheduler
            .wait_any(id, vec![source.clone()], 0, &|| panic!(
                "completed wait has no deadline"
            ))
            .unwrap(),
        ready(Err(KernelError::TimedOut), 0)
    );
    assert_eq!(
        scheduler
            .wait_any(id, vec![source.clone()], -1, &|| panic!(
                "completed wait has no deadline"
            ))
            .unwrap(),
        ready(Err(KernelError::Cancelled), 0)
    );
    scheduler.request_termination(id).unwrap();
    scheduler.signal(&source).unwrap();
    assert_eq!(
        scheduler
            .wait_any(id, vec![source.clone()], -1, &|| panic!(
                "completed wait has no deadline"
            ))
            .unwrap(),
        ready(Ok(()), 0)
    );
    source.clear_in(&scheduler);
    assert_eq!(
        scheduler
            .wait_any(id, vec![source], -1, &|| panic!(
                "completed wait has no deadline"
            ))
            .unwrap(),
        ready(Err(KernelError::ThreadTerminating), 0)
    );
}

#[test]
fn duplicate_wait_indices_lifetime_and_stale_timer_cleanup() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = add(&mut scheduler, 1, 10, 0);
    let source = SyncObject::new(&scheduler.wake_handle(), false);
    let weak = Arc::downgrade(&source);
    assert_eq!(
        scheduler
            .wait_any(id, vec![source.clone(), source.clone()], 10, &|| 0)
            .unwrap(),
        WaitStart::Pending
    );
    scheduler.signal(&source).unwrap();
    drop(source);
    assert_eq!(scheduler.take_completion(id).unwrap().unwrap().index, 1);
    assert!(weak.upgrade().is_none());
    assert_eq!(scheduler.next_deadline(), None);
    scheduler.wait_any(id, vec![], 50, &|| 0).unwrap();
    scheduler.advance_to(10).unwrap();
    assert_eq!(scheduler.thread(id).unwrap().status, ThreadStatus::Waiting);
    assert!(scheduler.take_completion(id).unwrap().is_none());
    scheduler.advance_to(50).unwrap();
    assert_eq!(
        scheduler.take_completion(id).unwrap().unwrap().result,
        Err(KernelError::TimedOut)
    );
}

#[test]
fn equal_deadlines_wake_fifo_and_sleep_succeeds_without_object() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let first = add(&mut scheduler, 1, 10, 0);
    let second = add(&mut scheduler, 2, 10, 0);
    scheduler.sleep(first, 10, &|| 0).unwrap();
    scheduler.sleep(second, 10, &|| 0).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), None);
    scheduler.advance_to(10).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
    assert_eq!(
        scheduler.take_completion(first).unwrap().unwrap().result,
        Ok(())
    );
    assert_eq!(
        scheduler.take_completion(second).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn cancellation_wakes_waiter_but_latches_for_non_sync_wait() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = add(&mut scheduler, 1, 10, 0);
    scheduler.wait_any(id, vec![], 10, &|| 0).unwrap();
    scheduler.cancel_synchronization(id).unwrap();
    assert_eq!(
        scheduler.take_completion(id).unwrap().unwrap().result,
        Err(KernelError::Cancelled)
    );
    assert_eq!(scheduler.next_deadline(), None);
    scheduler.sleep(id, 10, &|| 0).unwrap();
    scheduler.cancel_synchronization(id).unwrap();
    assert_eq!(scheduler.thread(id).unwrap().status, ThreadStatus::Waiting);
    scheduler.advance_to(10).unwrap();
    assert_eq!(
        scheduler.take_completion(id).unwrap().unwrap().result,
        Ok(())
    );
    assert_eq!(
        scheduler.wait_any(id, vec![], 10, &|| 10).unwrap(),
        ready(Err(KernelError::Cancelled), 0)
    );
}

#[derive(Default)]
struct Words {
    values: Mutex<BTreeMap<u64, u32>>,
}
impl Words {
    fn put(&self, address: u64, value: u32) {
        self.values.lock().unwrap().insert(address, value);
    }
    fn get(&self, address: u64) -> u32 {
        self.values.lock().unwrap()[&address]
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
    /// Reads one word, or two consecutive words as a little-endian 64-bit value.
    fn atomic_read(&self, address: u64, bytes: u8) -> Result<u128, GuestMemoryError> {
        let values = self.values.lock().unwrap();
        let word = |address| {
            values
                .get(&address)
                .copied()
                .map(u128::from)
                .ok_or(GuestMemoryError::UnsupportedAccess)
        };
        match bytes {
            4 => word(address),
            8 => Ok(word(address)? | word(address + 4)? << 32),
            _ => Err(GuestMemoryError::UnsupportedAccess),
        }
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
fn mutex_inheritance_propagates_and_handoff_reassigns_waiters() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let owner = add(&mut scheduler, 1, 40, 0);
    let middle = add(&mut scheduler, 2, 20, 0);
    let urgent = add(&mut scheduler, 3, 5, 0);
    let words = Words::default();
    words.put(0x1000, 11 | 0x4000_0000);
    words.put(0x2000, 22 | 0x4000_0000);
    scheduler
        .arbitrate_lock(
            middle,
            Some(owner),
            11,
            crate::UserMutex {
                address: 0x1000,
                handle: 22,
            },
            &words,
            &|| 0,
        )
        .unwrap();
    scheduler
        .arbitrate_lock(
            urgent,
            Some(middle),
            22,
            crate::UserMutex {
                address: 0x2000,
                handle: 33,
            },
            &words,
            &|| 0,
        )
        .unwrap();
    assert_eq!(scheduler.thread(owner).unwrap().dynamic_priority, 5);
    assert_eq!(scheduler.thread(middle).unwrap().dynamic_priority, 5);
    scheduler.arbitrate_unlock(owner, 0x1000, &words).unwrap();
    assert_eq!(words.get(0x1000), 22);
    assert_eq!(scheduler.thread(owner).unwrap().dynamic_priority, 40);
    assert_eq!(
        scheduler.take_completion(middle).unwrap().unwrap().result,
        Ok(())
    );
    scheduler.arbitrate_unlock(middle, 0x2000, &words).unwrap();
    assert_eq!(words.get(0x2000), 33);
    assert_eq!(scheduler.thread(middle).unwrap().dynamic_priority, 20);
    assert_eq!(
        scheduler.take_completion(urgent).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn changed_mutex_waiter_priority_reinserts_after_equals() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let owner = add(&mut scheduler, 1, 30, 0);
    let first = add(&mut scheduler, 2, 5, 0);
    let second = add(&mut scheduler, 3, 10, 0);
    let words = Words::default();
    words.put(0x1000, 11 | 0x4000_0000);
    for (id, handle) in [(first, 22), (second, 33)] {
        scheduler
            .arbitrate_lock(
                id,
                Some(owner),
                11,
                crate::UserMutex {
                    address: 0x1000,
                    handle,
                },
                &words,
                &|| 0,
            )
            .unwrap();
    }
    scheduler.set_priority(first, 10, None).unwrap();
    scheduler.arbitrate_unlock(owner, 0x1000, &words).unwrap();
    assert_eq!(words.get(0x1000), 33 | 0x4000_0000);
    assert_eq!(
        scheduler.take_completion(second).unwrap().unwrap().result,
        Ok(())
    );
    assert_eq!(scheduler.take_completion(first).unwrap(), None);
}

#[test]
fn mutex_priority_fifo_keeps_wait_until_owner_destruction() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let owner = add(&mut scheduler, 1, 30, 0);
    let first = add(&mut scheduler, 2, 10, 0);
    let second = add(&mut scheduler, 3, 10, 0);
    let words = Words::default();
    words.put(0x1000, 11 | 0x4000_0000);
    for (id, handle) in [(first, 22), (second, 33)] {
        scheduler
            .arbitrate_lock(
                id,
                Some(owner),
                11,
                crate::UserMutex {
                    address: 0x1000,
                    handle,
                },
                &words,
                &|| 0,
            )
            .unwrap();
    }
    scheduler.arbitrate_unlock(owner, 0x1000, &words).unwrap();
    assert_eq!(words.get(0x1000), 22 | 0x4000_0000);
    scheduler.exit(first).unwrap();
    assert_eq!(scheduler.take_completion(second).unwrap(), None);
    assert_eq!(
        scheduler.thread(second).unwrap().status,
        ThreadStatus::Waiting
    );
    scheduler.retire(first).unwrap();
    assert_eq!(
        scheduler.take_completion(second).unwrap().unwrap().result,
        Err(KernelError::InvalidState)
    );
    assert_eq!(scheduler.thread(second).unwrap().dynamic_priority, 10);
}

#[test]
fn foreign_retirement_completes_mutex_waiter_without_a_poll() {
    let lock = SchedulerLock::new(Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    )));
    let owner = ThreadId(1);
    let waiter = {
        let mut scheduler = lock.lock().unwrap();
        scheduler
            .register(owner, 0x51, 30, 0, Arc::new(ExecutionControl::default()))
            .unwrap();
        let waiter = add(&mut scheduler, 2, 10, 0);
        let memory = Words::default();
        memory.put(0x1000, 11 | 0x4000_0000);
        scheduler
            .arbitrate_lock(
                waiter,
                Some(owner),
                11,
                crate::UserMutex {
                    address: 0x1000,
                    handle: 22,
                },
                &memory,
                &|| 0,
            )
            .unwrap();
        assert_eq!(scheduler.selected(0), None);
        waiter
    };
    let retiring = lock.clone();
    std::thread::spawn(move || retiring.lock().unwrap().retire(owner).unwrap())
        .join()
        .unwrap();
    let mut scheduler = lock.lock().unwrap();
    assert_eq!(scheduler.selected(0), Some(waiter));
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Err(KernelError::InvalidState)
    );
}

#[test]
fn a_publisher_blocks_until_the_owning_transaction_leaves() {
    let lock = SchedulerLock::new(Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    )));
    let (readable, writable) = crate::event_pair(&lock.wake_handle());
    let id = {
        let mut scheduler = lock.lock().unwrap();
        let id = add(&mut scheduler, 1, 10, 0);
        scheduler
            .wait_any(id, vec![readable.wait_source()], -1, &|| 0)
            .unwrap();
        id
    };
    let holder = lock.lock().unwrap();
    let (done, completed) = std::sync::mpsc::channel();
    let publisher = std::thread::spawn(move || {
        writable.signal();
        let _ = done.send(());
    });
    let published_before_release = completed.recv_timeout(std::time::Duration::from_millis(50));
    let pending_before_release = holder.selected(0).is_none();
    drop(holder);
    publisher.join().unwrap();
    assert!(
        matches!(
            published_before_release,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ),
        "mutation escaped its owning scheduler transaction"
    );
    assert!(pending_before_release);
    assert!(readable.is_signaled());
    let mut scheduler = lock.lock().unwrap();
    assert_eq!(scheduler.selected(0), Some(id));
    assert_eq!(
        scheduler.take_completion(id).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn decrement_arbitration_changes_word_even_when_predicate_fails() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = add(&mut scheduler, 1, 10, 0);
    let words = Words::default();
    words.put(0x1000, 5);
    assert_eq!(
        scheduler.wait_address(
            id,
            0x1000,
            crate::AddressWait {
                kind: ArbitrationType::DecrementAndLessThan,
                value: 3
            },
            0,
            &words,
            &|| 0
        ),
        Err(SchedulerError::Kernel(KernelError::InvalidState))
    );
    assert_eq!(words.get(0x1000), 4);
    assert_eq!(
        scheduler.wait_address(
            id,
            0x1000,
            crate::AddressWait {
                kind: ArbitrationType::DecrementAndLessThan,
                value: 5
            },
            0,
            &words,
            &|| 0
        ),
        Err(SchedulerError::Kernel(KernelError::TimedOut))
    );
    assert_eq!(words.get(0x1000), 3);
}

#[test]
fn address_signal_keeps_the_modify_addend_and_count_order() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let first = add(&mut scheduler, 1, 20, 0);
    let urgent = add(&mut scheduler, 2, 5, 0);
    let words = Words::default();
    words.put(0x1000, 7);
    for id in [first, urgent] {
        scheduler
            .wait_address(
                id,
                0x1000,
                crate::AddressWait {
                    kind: ArbitrationType::Equal,
                    value: 7,
                },
                -1,
                &words,
                &|| 0,
            )
            .unwrap();
    }
    scheduler
        .signal_address(0x51, 0x1000, SignalType::ModifyIfEqual, 7, 1, &words)
        .unwrap();
    assert_eq!(words.get(0x1000), 7);
    assert_eq!(
        scheduler.take_completion(urgent).unwrap().unwrap().result,
        Ok(())
    );
    assert!(scheduler.take_completion(first).unwrap().is_none());
    scheduler
        .signal_address(0x51, 0x1000, SignalType::ModifyIfEqual, 7, 0, &words)
        .unwrap();
    assert_eq!(words.get(0x1000), 5);
    scheduler
        .signal_address(0x51, 0x1000, SignalType::ModifyIfEqual, 5, 0, &words)
        .unwrap();
    assert_eq!(words.get(0x1000), 6);
    assert_eq!(
        scheduler.signal_address(0x51, 0x1000, SignalType::IncrementIfEqual, 4, 1, &words),
        Err(SchedulerError::Kernel(KernelError::InvalidState))
    );
    assert_eq!(words.get(0x1000), 6);
}

#[test]
fn empty_condition_signal_clears_guest_marker() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let words = Words::default();
    words.put(0x2000, 1);
    words.put(0x2004, 0x12345678);
    scheduler
        .signal_process_wide_key(0x51, 0x2000, 1, &words, |_| {
            panic!("an empty condition has no mutex owner")
        })
        .unwrap();
    assert_eq!(words.get(0x2000), 0);
    assert_eq!(words.get(0x2004), 0x12345678);
}

#[test]
fn condition_signal_waits_for_mutex_and_keeps_timeout_armed() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let waiter = add(&mut scheduler, 1, 5, 0);
    let owner = add(&mut scheduler, 2, 30, 0);
    let words = Words::default();
    words.put(0x1000, 11);
    words.put(0x2000, 0);
    scheduler
        .wait_process_wide_key(
            waiter,
            crate::UserMutex {
                address: 0x1000,
                handle: 11,
            },
            0x2000,
            100,
            &words,
            &|| 0,
        )
        .unwrap();
    assert_eq!(words.get(0x1000), 0);
    assert_eq!(words.get(0x2000), 1);
    words.put(0x1000, 22);
    scheduler
        .signal_process_wide_key(0x51, 0x2000, 1, &words, |handle| {
            (handle == 22).then_some(owner)
        })
        .unwrap();
    assert_eq!(words.get(0x1000), 22 | 0x4000_0000);
    assert_eq!(scheduler.thread(owner).unwrap().dynamic_priority, 5);
    assert_eq!(scheduler.next_deadline(), Some(100));
    scheduler.advance_to(100).unwrap();
    assert_eq!(scheduler.thread(owner).unwrap().dynamic_priority, 5);
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(owner));
    scheduler.yield_thread(owner, 0).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(waiter));
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Err(KernelError::TimedOut)
    );
    assert_eq!(scheduler.thread(owner).unwrap().dynamic_priority, 30);
}

#[test]
fn late_condition_signal_acquires_mutex_before_timeout_resume() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let waiter = add(&mut scheduler, 1, 5, 0);
    let words = Words::default();
    words.put(0x1000, 11);
    scheduler
        .wait_process_wide_key(
            waiter,
            crate::UserMutex {
                address: 0x1000,
                handle: 11,
            },
            0x2000,
            10,
            &words,
            &|| 0,
        )
        .unwrap();
    scheduler.advance_to(10).unwrap();
    scheduler
        .signal_process_wide_key(0x51, 0x2000, 1, &words, |_| None)
        .unwrap();
    assert_eq!(words.get(0x1000), 11);
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn late_mutex_unlock_overwrites_timeout_until_waiter_resumes() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let waiter = add(&mut scheduler, 1, 5, 0);
    let owner = add(&mut scheduler, 2, 30, 0);
    let words = Words::default();
    words.put(0x1000, 11);
    scheduler
        .wait_process_wide_key(
            waiter,
            crate::UserMutex {
                address: 0x1000,
                handle: 11,
            },
            0x2000,
            10,
            &words,
            &|| 0,
        )
        .unwrap();
    words.put(0x1000, 22);
    scheduler
        .signal_process_wide_key(0x51, 0x2000, 1, &words, |_| Some(owner))
        .unwrap();
    scheduler.advance_to(10).unwrap();
    scheduler.arbitrate_unlock(owner, 0x1000, &words).unwrap();
    assert_eq!(words.get(0x1000), 11);
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn late_address_signal_changes_word_and_result_before_resume() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let waiter = add(&mut scheduler, 1, 5, 0);
    let words = Words::default();
    words.put(0x1000, 7);
    scheduler
        .wait_address(
            waiter,
            0x1000,
            crate::AddressWait {
                kind: ArbitrationType::Equal,
                value: 7,
            },
            10,
            &words,
            &|| 0,
        )
        .unwrap();
    scheduler.advance_to(10).unwrap();
    scheduler
        .signal_address(0x51, 0x1000, SignalType::ModifyIfEqual, 7, 0, &words)
        .unwrap();
    assert_eq!(words.get(0x1000), 5);
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Ok(())
    );
    scheduler
        .signal_address(0x51, 0x1000, SignalType::ModifyIfEqual, 5, 0, &words)
        .unwrap();
    assert_eq!(words.get(0x1000), 6);
}

#[test]
fn equal64_address_wait_compares_the_whole_word() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx2,
    ));
    let waiter = add(&mut scheduler, 1, 5, 0);
    let words = Words::default();
    words.put(0x1000, 7);
    words.put(0x1004, 1);
    let wait = |scheduler: &mut Scheduler, value| {
        scheduler.wait_address(
            waiter,
            0x1000,
            crate::AddressWait {
                kind: ArbitrationType::Equal64,
                value,
            },
            10,
            &words,
            &|| 0,
        )
    };
    // Equal low words with different high words do not wait.
    assert_eq!(
        wait(&mut scheduler, 7),
        Err(SchedulerError::Kernel(KernelError::InvalidState))
    );
    assert_eq!(wait(&mut scheduler, 0x1_0000_0007), Ok(true));
    scheduler
        .signal_address(0x51, 0x1000, SignalType::Signal, 0, 1, &words)
        .unwrap();
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn resumed_address_timeout_removes_waiter_before_a_later_signal() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let waiter = ThreadId(1);
    scheduler
        .register(waiter, 0x52, 5, 0, Arc::new(ExecutionControl::default()))
        .unwrap();
    scheduler.start(waiter).unwrap();
    let words = Words::default();
    words.put(0x1000, 7);
    scheduler
        .wait_address(
            waiter,
            0x1000,
            crate::AddressWait {
                kind: ArbitrationType::Equal,
                value: 7,
            },
            10,
            &words,
            &|| 0,
        )
        .unwrap();
    scheduler.advance_to(10).unwrap();
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Err(KernelError::TimedOut)
    );
    scheduler.sleep(waiter, 20, &|| 10).unwrap();
    scheduler
        .signal_address(0x52, 0x1000, SignalType::ModifyIfEqual, 7, 0, &words)
        .unwrap();
    assert_eq!(words.get(0x1000), 8);
    assert_eq!(scheduler.take_completion(waiter).unwrap(), None);
    scheduler.advance_to(30).unwrap();
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn resumed_condition_timeout_removes_waiter_before_later_signal() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let waiter = ThreadId(1);
    scheduler
        .register(waiter, 0x52, 5, 0, Arc::new(ExecutionControl::default()))
        .unwrap();
    scheduler.start(waiter).unwrap();
    let words = Words::default();
    words.put(0x1000, 11);
    words.put(0x2000, 0);
    scheduler
        .wait_process_wide_key(
            waiter,
            crate::UserMutex {
                address: 0x1000,
                handle: 11,
            },
            0x2000,
            10,
            &words,
            &|| 0,
        )
        .unwrap();
    scheduler.advance_to(10).unwrap();
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Err(KernelError::TimedOut)
    );
    scheduler.sleep(waiter, 20, &|| 10).unwrap();
    scheduler
        .signal_process_wide_key(0x52, 0x2000, 1, &words, |_| None)
        .unwrap();
    assert_eq!(words.get(0x1000), 0);
    assert_eq!(words.get(0x2000), 0);
    assert_eq!(scheduler.take_completion(waiter).unwrap(), None);
    scheduler.advance_to(30).unwrap();
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn late_object_signal_preserves_timeout_result() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let waiter = add(&mut scheduler, 1, 5, 0);
    let source = SyncObject::new(&scheduler.wake_handle(), false);
    scheduler
        .wait_any(waiter, vec![source.clone()], 10, &|| 0)
        .unwrap();
    scheduler.advance_to(10).unwrap();
    scheduler.signal(&source).unwrap();
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Err(KernelError::TimedOut)
    );
}

#[test]
fn pin_defers_affinity_priority_and_user_pause_until_unpin() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = add(&mut scheduler, 1, 20, 0);
    scheduler.pin(id, 0, 0xffff_ffff_ffff_fffc).unwrap();
    assert!(!scheduler.activity_is_complete(id).unwrap());
    assert_eq!(scheduler.thread(id).unwrap().base_priority, 1);
    scheduler.set_affinity(id, 1, 3).unwrap();
    scheduler.set_priority(id, 25, None).unwrap();
    scheduler.set_activity(id, true).unwrap();
    assert_eq!(scheduler.thread(id).unwrap().affinity, 1);
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(id));
    scheduler.unpin(id).unwrap();
    assert!(scheduler.activity_is_complete(id).unwrap());
    assert_eq!(scheduler.thread(id).unwrap().base_priority, 25);
    assert_eq!(scheduler.thread(id).unwrap().affinity, 3);
    assert_eq!(selected_at_leave(&mut scheduler, 0), None);
    assert_eq!(selected_at_leave(&mut scheduler, 1), None);
    scheduler.set_activity(id, false).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 1), Some(id));
}

#[test]
fn unchanged_pin_priority_and_affinity_preserve_original_fifo() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let first = add(&mut scheduler, 1, 1, 0);
    add(&mut scheduler, 2, 1, 0);
    scheduler.pin(first, 0, 0xffff_ffff_ffff_fffc).unwrap();
    scheduler.unpin(first).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
}

#[test]
fn retired_pin_keeps_core_selection_shadow_without_ownership() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = ThreadId(1);
    let control = Arc::new(ExecutionControl::default());
    scheduler
        .register(target, 0x51, 20, 0, control.clone())
        .unwrap();
    scheduler.start(target).unwrap();
    add(&mut scheduler, 2, 30, 0);
    scheduler.pin(target, 0, 0xffff_ffff_ffff_fffc).unwrap();
    scheduler.exit(target).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), None);
    scheduler.retire(target).unwrap();
    assert_eq!(scheduler.pinned_thread(0x51, 0), Some(target));
    assert_eq!(selected_at_leave(&mut scheduler, 0), None);
    assert_eq!(Arc::strong_count(&control), 1);

    let foreign = ThreadId(3);
    scheduler
        .register(foreign, 0x52, 10, 0, Arc::new(ExecutionControl::default()))
        .unwrap();
    scheduler.start(foreign).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(foreign));
    assert_eq!(scheduler.pinned_thread(0x52, 0), None);
    scheduler.pin(foreign, 0, 0xffff_ffff_ffff_fffc).unwrap();
    assert_eq!(scheduler.pinned_thread(0x52, 0), Some(foreign));
    scheduler.unpin(foreign).unwrap();
    assert_eq!(scheduler.pinned_thread(0x52, 0), None);
    assert_eq!(scheduler.pinned_thread(0x51, 0), Some(target));
}

#[test]
fn unpin_fault_keeps_process_pin_entry() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = add(&mut scheduler, 1, 20, 0);
    scheduler.pin(target, 0, 0xffff_ffff_ffff_fffc).unwrap();
    scheduler.set_affinity(target, 1, 2).unwrap();
    assert!(matches!(
        scheduler.unpin(target),
        Err(SchedulerError::QueueNode { .. })
    ));
    assert_eq!(scheduler.pinned_thread(0x51, 0), Some(target));
}

#[test]
fn wait_queue_fault_precedes_timer_registration() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = add(&mut scheduler, 1, 1, 0);
    scheduler.pin(target, 0, 0xffff_ffff_ffff_fffc).unwrap();
    scheduler.set_affinity(target, 1, 2).unwrap();
    scheduler.unpin(target).unwrap();
    let source = SyncObject::new(&scheduler.wake_handle(), false);
    let weak = Arc::downgrade(&source);
    assert_eq!(
        scheduler.wait_any(target, vec![source], 10, &|| 0),
        Err(SchedulerError::QueueNode {
            thread: target,
            core: 1
        })
    );
    assert_eq!(
        scheduler.thread(target).unwrap().status,
        ThreadStatus::Waiting
    );
    assert_eq!(scheduler.next_deadline(), None);
    assert!(weak.upgrade().is_some());
}

#[test]
fn exit_queue_fault_precedes_cpu_stop() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = ThreadId(1);
    let control = Arc::new(ExecutionControl::default());
    scheduler
        .register(target, 0x51, 1, 0, control.clone())
        .unwrap();
    scheduler.start(target).unwrap();
    scheduler.pin(target, 0, 0xffff_ffff_ffff_fffc).unwrap();
    scheduler.set_affinity(target, 1, 2).unwrap();
    scheduler.unpin(target).unwrap();
    assert_eq!(
        scheduler.exit(target),
        Err(SchedulerError::QueueNode {
            thread: target,
            core: 1
        })
    );
    assert_eq!(
        scheduler.thread(target).unwrap().status,
        ThreadStatus::Exited
    );
    assert!(scheduler.thread(target).unwrap().termination_requested);
    assert!(!control.is_stopped());
}

#[test]
fn restored_affinity_excluding_pin_core_keeps_queue_node_fault() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = add(&mut scheduler, 1, 20, 0);
    scheduler.pin(target, 0, 0xffff_ffff_ffff_fffc).unwrap();
    scheduler.set_affinity(target, 1, 2).unwrap();
    assert_eq!(
        scheduler.unpin(target),
        Err(SchedulerError::QueueNode {
            thread: target,
            core: 1
        })
    );
    let record = scheduler.thread(target).unwrap();
    assert_eq!(
        (
            record.base_priority,
            record.dynamic_priority,
            record.active_core,
            record.affinity
        ),
        (20, 20, 0, 2)
    );
}

#[test]
fn unchanged_pin_priority_keeps_wrong_core_until_affinity_fault() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = add(&mut scheduler, 1, 1, 0);
    scheduler.pin(target, 0, 0xffff_ffff_ffff_fffc).unwrap();
    scheduler.set_affinity(target, 1, 2).unwrap();
    scheduler.unpin(target).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(target));
    assert_eq!(selected_at_leave(&mut scheduler, 1), None);
    assert_eq!(
        scheduler.set_affinity(target, 0, 3),
        Err(SchedulerError::QueueNode {
            thread: target,
            core: 1
        })
    );
}

#[test]
fn termination_keeps_high_priority_fifo_and_self_boost_prepends() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let first = add(&mut scheduler, 1, 10, 0);
    add(&mut scheduler, 2, 10, 0);
    scheduler.request_termination(first).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    add(&mut scheduler, 3, 15, 0);
    let target = add(&mut scheduler, 4, 30, 0);
    scheduler
        .request_termination_from(target, Some(target))
        .unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(target));
}

#[test]
fn exited_thread_clears_context_activity_permission() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = add(&mut scheduler, 1, 10, 0);
    scheduler.set_activity(target, true).unwrap();
    assert_eq!(scheduler.is_context_available(target), Ok(true));
    scheduler.exit(target).unwrap();
    assert_eq!(
        scheduler.is_context_available(target),
        Err(KernelError::InvalidState)
    );
}

#[test]
fn retirement_fault_leaves_owner_record_and_waiter_state() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let owner = ThreadId(1);
    scheduler
        .register(owner, 0x51, 30, 0, Arc::new(ExecutionControl::default()))
        .unwrap();
    let waiter = add(&mut scheduler, 2, 10, 0);
    let memory = Words::default();
    memory.put(0x1000, 11 | 0x4000_0000);
    scheduler
        .arbitrate_lock(
            waiter,
            Some(owner),
            11,
            crate::UserMutex {
                address: 0x1000,
                handle: 22,
            },
            &memory,
            &|| 0,
        )
        .unwrap();
    scheduler.set_priority(waiter, -1, None).unwrap();
    assert_eq!(
        scheduler.retire(owner),
        Err(SchedulerError::PriorityIndex(-1))
    );
    assert!(scheduler.thread(owner).is_ok());
    assert_eq!(
        scheduler.thread(waiter).unwrap().status,
        ThreadStatus::Runnable
    );
    assert_eq!(
        scheduler.take_completion(waiter).unwrap().unwrap().result,
        Err(KernelError::InvalidState)
    );
}

#[test]
fn unchanged_affinity_keeps_fifo_and_core_keeps_signed_shift() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let first = add(&mut scheduler, 1, 10, 0);
    let second = add(&mut scheduler, 2, 10, 0);
    scheduler.set_affinity(first, 0, 1).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
    scheduler.set_activity(first, true).unwrap();
    assert!(scheduler.activity_is_complete(first).unwrap());
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(second));
    scheduler.set_affinity(second, -1, 1).unwrap();
    assert_eq!(
        scheduler.set_affinity(second, -3, 1),
        Err(SchedulerError::Kernel(KernelError::InvalidCombination))
    );
    assert_eq!(scheduler.thread(second).unwrap().preferred_core, -1);
}

#[test]
fn pinned_waiter_lists_target_and_caller_stays_paused_on_unpin() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = add(&mut scheduler, 1, 20, 0);
    let caller = add(&mut scheduler, 2, 10, 1);
    let other = add(&mut scheduler, 3, 10, 2);
    scheduler.pin(target, 0, 0xffff_ffff_ffff_fffc).unwrap();
    scheduler
        .wait_any(
            target,
            vec![SyncObject::new(&scheduler.wake_handle(), false)],
            -1,
            &|| 0,
        )
        .unwrap();
    scheduler.set_activity(target, true).unwrap();
    scheduler
        .block_on_pinned_target(caller, target, &|| 0)
        .unwrap();
    assert_eq!(
        scheduler.block_on_pinned_target(other, target, &|| 0),
        Err(SchedulerError::PinnedWaiterNode(target))
    );
    assert_eq!(
        scheduler.thread(other).unwrap().status,
        ThreadStatus::Runnable
    );
    scheduler.unpin(target).unwrap();
    assert_eq!(
        scheduler.take_completion(target).unwrap().unwrap().result,
        Err(KernelError::TimedOut)
    );
    assert_eq!(
        scheduler.thread(caller).unwrap().status,
        ThreadStatus::Waiting
    );
    assert_eq!(scheduler.take_completion(caller).unwrap(), None);
    scheduler.request_termination(caller).unwrap();
    assert_eq!(
        scheduler.take_completion(caller).unwrap().unwrap().result,
        Err(KernelError::ThreadTerminating)
    );
}

#[test]
fn wrapped_positive_sleep_waits_indefinitely() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = add(&mut scheduler, 1, 10, 0);
    let next = add(&mut scheduler, 2, 10, 0);
    scheduler
        .sleep_timeout(target, i64::MAX.wrapping_add(105), &|| {
            panic!("infinite wait has no deadline")
        })
        .unwrap();
    assert_eq!(
        scheduler.thread(target).unwrap().status,
        ThreadStatus::Waiting
    );
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(next));
    assert_eq!(scheduler.next_deadline(), None);
    scheduler.advance_to(i64::MAX as u64).unwrap();
    assert_eq!(scheduler.take_completion(target).unwrap(), None);
    scheduler.request_termination(target).unwrap();
    assert_eq!(
        scheduler.take_completion(target).unwrap().unwrap().result,
        Err(KernelError::ThreadTerminating)
    );
}

#[test]
fn overflowed_wait_deadline_clamps_to_the_signed_maximum() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let target = add(&mut scheduler, 1, 10, 0);
    scheduler.sleep(target, i64::MAX, &|| 1).unwrap();
    assert_eq!(scheduler.next_deadline(), Some(i64::MAX as u64));
    scheduler.advance_to(i64::MAX as u64).unwrap();
    assert_eq!(
        scheduler.take_completion(target).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn termination_wakes_wait_and_initialized_thread_cannot_restart() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = add(&mut scheduler, 1, 30, 0);
    let termination = Arc::new(std::sync::atomic::AtomicBool::new(false));
    scheduler
        .attach_termination_flag(id, termination.clone())
        .unwrap();
    assert!(!termination.load(std::sync::atomic::Ordering::Acquire));
    scheduler.wait_any(id, vec![], 100, &|| 0).unwrap();
    scheduler.request_termination(id).unwrap();
    assert!(termination.load(std::sync::atomic::Ordering::Acquire));
    assert_eq!(scheduler.next_deadline(), None);
    assert_eq!(scheduler.thread(id).unwrap().base_priority, 15);
    assert_eq!(
        scheduler.take_completion(id).unwrap().unwrap().result,
        Err(KernelError::ThreadTerminating)
    );
    scheduler.exit(id).unwrap();
    scheduler.unregister(id).unwrap();
    assert_eq!(Arc::strong_count(&termination), 1);
    let unused = ThreadId(2);
    scheduler
        .register(unused, 0x51, 20, 0, Arc::new(ExecutionControl::default()))
        .unwrap();
    scheduler.request_termination(unused).unwrap();
    let late_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    scheduler
        .attach_termination_flag(unused, late_flag.clone())
        .unwrap();
    assert!(late_flag.load(std::sync::atomic::Ordering::Acquire));
    assert_eq!(
        scheduler.start(unused),
        Err(SchedulerError::Kernel(KernelError::ThreadTerminating))
    );
    scheduler.unregister(unused).unwrap();
    assert!(scheduler.thread(unused).is_err());
}

#[test]
fn realtime_scheduler_commits_foreign_signal_without_a_poll() {
    let lock = SchedulerLock::new(
        Scheduler::realtime(crate::GuestPlatform::for_target(
            jinnxd_content::GuestTarget::Nx1,
        ))
        .unwrap(),
    );
    let wake = lock.lock().unwrap().wake_handle();
    let id = add(&mut lock.lock().unwrap(), 1, 10, 0);
    let source = SyncObject::new(&wake, false);
    {
        let mut scheduler = lock.lock().unwrap();
        scheduler
            .wait_any(id, vec![source.clone()], 1_000_000_000, &|| {
                panic!("native deadline uses its own clock")
            })
            .unwrap();
    }
    std::thread::spawn(move || wake.signal(&source))
        .join()
        .unwrap();
    assert_eq!(
        lock.lock()
            .unwrap()
            .take_completion(id)
            .unwrap()
            .unwrap()
            .result,
        Ok(())
    );
    drop(lock);
}

#[test]
fn realtime_preemption_rotates_once_after_late_host_wakeup() {
    let mut scheduler = Scheduler::realtime(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ))
    .unwrap();
    let first = add(&mut scheduler, 1, 59, 0);
    let second = add(&mut scheduler, 2, 59, 0);
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
    scheduler.advance_to(50_000_000).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(second));
    scheduler.advance_to(59_999_999).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(second));
    scheduler.advance_to(60_000_000).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(first));
}

#[test]
fn foreign_host_signal_completes_its_own_kernel_wait() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = ThreadId(1);
    let control = Arc::new(ExecutionControl::default());
    scheduler
        .register(id, 0x51, 10, 0, control.clone())
        .unwrap();
    scheduler.start(id).unwrap();
    let source = SyncObject::new(&scheduler.wake_handle(), false);
    scheduler
        .wait_any(id, vec![source.clone()], -1, &|| 0)
        .unwrap();
    let engine = CpuEngine::native(
        Arc::new(Words::default()),
        ProcessArchitecture::Aarch64,
        CpuOptions {
            workers: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = ExecutionContext::with_control(control, Default::default());
    let _ = engine.run(&mut context, 1, SystemRegisters::default());
    let lock = SchedulerLock::new(scheduler);
    let publish = source.clone();
    std::thread::spawn(move || publish.set_signaled(true))
        .join()
        .unwrap();
    assert!(matches!(
        engine.run(&mut context, 1, SystemRegisters::default()).exit,
        ExecutionExit::Fetch { .. }
    ));
    source.clear();
    let mut scheduler = lock.lock().unwrap();
    scheduler.poll().unwrap();
    assert_eq!(
        scheduler.take_completion(id).unwrap().unwrap().result,
        Ok(())
    );
}

#[test]
fn wait_span_observes_readiness_beyond_guest_handle_limit() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let id = add(&mut scheduler, 1, 10, 0);
    let mut objects: Vec<Arc<SyncObject>> =
        vec![SyncObject::new(&scheduler.wake_handle(), false); 65];
    objects.push(SyncObject::new(&scheduler.wake_handle(), true));
    let WaitStart::Ready(completion) = scheduler.wait_any(id, objects, 0, &|| 0).unwrap() else {
        panic!("ready native span should not park");
    };
    assert_eq!(completion.result, Ok(()));
    assert_eq!(completion.index, 65);
    assert_eq!(scheduler.thread(id).unwrap().status, ThreadStatus::Runnable);
}

#[test]
fn signals_complete_waits_in_signal_order_not_wait_order() {
    let mut scheduler = Scheduler::new(crate::GuestPlatform::for_target(
        jinnxd_content::GuestTarget::Nx1,
    ));
    let runner = add(&mut scheduler, 1, 10, 0);
    let first = add(&mut scheduler, 2, 20, 0);
    let second = add(&mut scheduler, 3, 20, 0);
    let first_source = SyncObject::new(&scheduler.wake_handle(), false);
    let second_source = SyncObject::new(&scheduler.wake_handle(), false);
    scheduler
        .wait_any(first, vec![first_source.clone()], -1, &|| 0)
        .unwrap();
    scheduler
        .wait_any(second, vec![second_source.clone()], -1, &|| 0)
        .unwrap();
    // A signal nobody waits on completes nothing and rescans nothing.
    scheduler
        .signal(&SyncObject::new(&scheduler.wake_handle(), false))
        .unwrap();
    // Signalling an object reschedules its waiters as it is signalled; the later-waiting thread is
    // signalled first.
    scheduler.signal(&second_source).unwrap();
    scheduler.signal(&first_source).unwrap();
    scheduler.poll().unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(runner));
    scheduler.suspend(runner, PauseReason::Thread).unwrap();
    assert_eq!(selected_at_leave(&mut scheduler, 0), Some(second));
}
