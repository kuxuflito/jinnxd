use super::*;
use std::sync::{Condvar, mpsc};
use std::time::Duration;

fn registry_process(
    cores: usize,
    debugger: bool,
) -> (Arc<Mutex<crate::ProcessRegistry>>, Arc<Process>) {
    let mut registry = crate::test_support::registry(0x2000000).unwrap();
    let memory = tests::prepared_instructions(
        7,
        0x2000,
        44,
        2,
        &[7 | (63 << 4) | (3 << 24)],
        &[0xd40003c1, 0xd53bd061, 0xf9000020, 0xd4000141],
    );
    let pid = registry
        .create_application(memory, tests::config())
        .unwrap();
    let process = registry.process(pid).unwrap();
    process.set_execution_paused(true).unwrap();
    if debugger {
        crate::test_support::enable_debugger(&process);
    }
    process.start().unwrap();
    process
        .scheduler
        .lock()
        .unwrap()
        .set_affinity(process.main_thread_id(), 2, 1 << 2)
        .unwrap();
    let entry = process.memory().unwrap().entrypoint();
    for core in [0, 1, 3].into_iter().take(cores - 1) {
        let handle = process.create_thread(entry, 0, 0, 44, core).unwrap();
        let slot = process
            .handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(handle)
            .unwrap();
        process
            .scheduler
            .lock()
            .unwrap()
            .set_affinity(slot.identity.id, core, 1 << core)
            .unwrap();
        process.start_thread(slot).unwrap();
    }
    (Arc::new(Mutex::new(registry)), process)
}

fn second_process(
    registry: &Arc<Mutex<crate::ProcessRegistry>>,
    config: ProcessConfig,
) -> Arc<Process> {
    let memory = tests::prepared_instructions(
        7,
        0x2000,
        44,
        1,
        &[7 | (63 << 4) | (3 << 24)],
        &[0xd40003c1, 0x14000000, 0xd4000141],
    );
    let mut registry = registry.lock().unwrap();
    let pid = registry.create_application(memory, config).unwrap();
    let process = registry
        .guest_processes()
        .into_iter()
        .find(|process| process.identity.id == pid)
        .unwrap();
    process.set_execution_paused(true).unwrap();
    process.start().unwrap();
    process
        .scheduler
        .lock()
        .unwrap()
        .set_affinity(process.main_thread_id(), 1, 1 << 1)
        .unwrap();
    process
}

fn tls_result(slot: &ThreadSlot) -> u64 {
    let mut bytes = [0; 8];
    slot.thread.tls_frame.read(0, &mut bytes).unwrap();
    u64::from_le_bytes(bytes)
}

#[test]
fn four_cores_complete_svcs_without_registry_serialization() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let (registry, process) = registry_process(4, false);
    let slots: Vec<_> = process
        .running
        .lock()
        .unwrap()
        .slots
        .values()
        .cloned()
        .collect();
    let (entered_tx, entered_rx) = mpsc::channel();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let counter_release = release.clone();
    process.kernel.set_guest_counter(Some(Arc::new(move || {
        entered_tx.send(std::thread::current().id()).unwrap();
        let (ready, changed) = &*counter_release;
        let ready = ready.lock().unwrap();
        let (ready, timeout) = changed
            .wait_timeout_while(ready, Duration::from_secs(5), |ready| !*ready)
            .unwrap();
        assert!(
            *ready && !timeout.timed_out(),
            "native SVC gates were not released"
        );
        97
    })));
    process.set_execution_paused(false).unwrap();
    let entered: Vec<_> = (0..4)
        .map(|_| entered_rx.recv_timeout(Duration::from_secs(2)))
        .collect();
    let registry_available = registry.try_lock().is_ok();
    {
        let (ready, changed) = &*release;
        *ready.lock().unwrap() = true;
        changed.notify_all();
    }
    tests::wait_native(&process);
    assert!(
        entered.iter().all(Result::is_ok),
        "four same-process SVCs did not overlap"
    );
    let native: std::collections::HashSet<_> = entered.into_iter().map(Result::unwrap).collect();
    assert_eq!(native.len(), 4);
    assert!(!native.contains(&std::thread::current().id()));
    assert!(registry_available, "SVC completion held the registry");
    for slot in slots {
        assert_eq!(tls_result(&slot), 97);
    }
    assert!(process.halt().is_none());
}

#[test]
fn native_svc_runs_once_without_subsequent_admission() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let (_registry, process) = registry_process(1, false);
    let slot = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = calls.clone();
    process.kernel.set_guest_counter(Some(Arc::new(move || {
        count.fetch_add(1, Ordering::AcqRel);
        99
    })));
    process.set_execution_paused(false).unwrap();
    tests::wait_native(&process);
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert_eq!(tls_result(&slot), 99);
    for paused in [true, false, true, false] {
        process.set_execution_paused(paused).unwrap();
    }
    assert_eq!(calls.load(Ordering::Acquire), 1);
    assert_eq!(tls_result(&slot), 99);
}

#[test]
fn detached_execution_owner_keeps_callback_memory_until_join() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let (registry, process) = registry_process(1, false);
    let weak_memory = Arc::downgrade(&process.resources.memory.0);
    let limit = process.resources.resource_limit.clone();
    let (entered, observation) = mpsc::channel();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let counter_release = release.clone();
    process.kernel.set_guest_counter(Some(Arc::new(move || {
        entered.send(()).unwrap();
        let (ready, changed) = &*counter_release;
        let ready = ready.lock().unwrap();
        let (ready, _) = changed
            .wait_timeout_while(ready, Duration::from_secs(5), |ready| !*ready)
            .unwrap();
        assert!(*ready, "detached callback was not released");
        123
    })));
    process.set_execution_paused(false).unwrap();
    let observed = observation.recv_timeout(Duration::from_secs(2));
    let owner = registry
        .lock()
        .unwrap()
        .remove(process.identity.id)
        .unwrap();
    let backing_retained = weak_memory.upgrade().is_some();
    let charge = limit.values(Resource::Thread).current;
    {
        let (ready, changed) = &*release;
        *ready.lock().unwrap() = true;
        changed.notify_all();
    }
    tests::wait_native(&process);
    observed.unwrap();
    assert_eq!(charge, 1);
    assert!(backing_retained);
    owner.shutdown().unwrap();
    assert!(process.memory().is_none());
    assert_eq!(limit.values(Resource::Thread).current, 0);
    drop(owner);
    drop(process);
    assert!(weak_memory.upgrade().is_none());
}

#[test]
fn new_guest_runs_without_refreshing_registry_snapshot() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let (registry, application) = registry_process(1, false);
    let old = registry.lock().unwrap().guest_processes();
    let mut registry_guard = registry.lock().unwrap();
    let memory = tests::prepared_instructions(
        7,
        0x2000,
        44,
        1,
        &[7 | (63 << 4) | (3 << 24)],
        &[0xd40003c1, 0xd53bd061, 0xf9000020, 0xd4000141],
    );
    let pid = registry_guard
        .create_application(memory, application.config)
        .unwrap();
    let process = registry_guard.process(pid).unwrap();
    drop(registry_guard);
    process.set_execution_paused(true).unwrap();
    process.kernel.set_guest_counter(Some(Arc::new(|| 77)));
    process.start().unwrap();
    let slot = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    process.set_execution_paused(false).unwrap();
    tests::wait_native(&process);
    assert!(!old.iter().any(|process| process.identity.id == pid));
    assert_eq!(tls_result(&slot), 77);
    assert!(process.halt().is_none());
}

#[test]
fn retired_thread_records_free_resources_without_accumulation() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let (_registry, process) = registry_process(1, false);
    let baseline = process
        .resources
        .resource_limit
        .values(Resource::Thread)
        .current;
    let entry = process.memory().unwrap().entrypoint();
    for _ in 0..32 {
        let handle = process.create_thread(entry, 0, 0, 44, 0).unwrap();
        let object = process.handles.lock().unwrap().remove(handle).unwrap();
        assert!(matches!(
            object.release(&crate::RetirementContext::native()).unwrap(),
            ()
        ));
        assert_eq!(
            process
                .resources
                .resource_limit
                .values(Resource::Thread)
                .current,
            baseline
        );
        assert_eq!(process.threads.lock().unwrap().len(), 1);
    }
}

#[test]
fn delayed_backing_expiry_reclaims_target_thread_registration() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let (registry, caller) = registry_process(1, false);
    let target = second_process(&registry, caller.config);
    let baseline = target
        .resources
        .resource_limit
        .values(Resource::Thread)
        .current;
    let handle = target
        .create_thread(target.memory().unwrap().entrypoint(), 0, 0, 44, 0)
        .unwrap();
    let slot = target
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(handle)
        .unwrap();
    let id = slot.identity.id;
    let foreign = caller.handles.lock().unwrap().insert(slot.clone()).unwrap();
    let original = target.handles.lock().unwrap().remove(handle).unwrap();
    assert!(matches!(
        original
            .release(&crate::RetirementContext::native())
            .unwrap(),
        ()
    ));
    let foreign = caller.handles.lock().unwrap().remove(foreign).unwrap();
    assert!(matches!(
        foreign
            .release(&crate::RetirementContext::native())
            .unwrap(),
        ()
    ));
    assert_eq!(
        target
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        baseline
    );
    assert!(target.threads.lock().unwrap().contains_key(&id));
    assert!(matches!(
        target.scheduler.lock().unwrap().thread(id),
        Err(KernelError::InvalidHandle)
    ));
    let backing = Arc::downgrade(&slot);
    drop(slot);
    assert!(
        !target.threads.lock().unwrap().contains_key(&id),
        "canonical expiry did not publish target cleanup"
    );
    assert!(backing.upgrade().is_none());
    assert!(matches!(
        target.scheduler.lock().unwrap().thread(id),
        Err(KernelError::InvalidHandle)
    ));
}

#[test]
fn created_threads_observe_debugger_resume_at_publication() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let (_registry, process) = registry_process(1, true);
    let entry = process.memory().unwrap().entrypoint();
    for _ in 0..32 {
        process.debug_stop().unwrap();
        let policy = process.debugger.lock().unwrap();
        let handle = std::thread::scope(|scope| {
            let created = scope.spawn(|| process.create_thread(entry, 0, 0, 44, 0));
            // Let construction reach publication while debugger policy is held.
            std::thread::sleep(Duration::from_millis(20));
            let (waiting_tx, waiting_rx) = mpsc::sync_channel(0);
            let target = &process;
            let resumed = scope.spawn(move || {
                waiting_tx.send(()).unwrap();
                target.debug_resume(None)
            });
            waiting_rx.recv().unwrap();
            std::thread::sleep(Duration::from_millis(20));
            drop(policy);
            resumed.join().unwrap().unwrap();
            created.join().unwrap().unwrap()
        });
        let slot = process
            .handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(handle)
            .unwrap();
        let paused = process
            .scheduler
            .lock()
            .unwrap()
            .thread(slot.identity.id)
            .unwrap()
            .pause;
        let action = process.handles.lock().unwrap().remove(handle).unwrap();
        assert!(matches!(
            action.release(&crate::RetirementContext::native()).unwrap(),
            ()
        ));
        drop(slot);
        assert_eq!(
            paused & crate::PauseReason::Thread as u16,
            0,
            "thread remained paused after the concurrent debugger resume"
        );
    }
}

#[test]
fn self_termination_completes_each_core_and_releases_charges() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let (_registry, process) = registry_process(4, false);
    let handle = process
        .handles
        .lock()
        .unwrap()
        .insert(process.identity())
        .unwrap();
    let slot = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    crate::runtime::tests::thread_context(&process, &slot.thread)
        .unwrap()
        .state
        .registers
        .x[0] = handle.into();
    process
        .debug_write_memory(
            process.memory().unwrap().entrypoint(),
            &0xd4000f61u32.to_le_bytes(),
        )
        .unwrap();
    process.set_execution_paused(false).unwrap();
    tests::wait_native(&process);
    assert!(process.halt().is_none());
    assert_eq!(process.status(), ProcessStatus::Exited);
    assert_eq!(
        crate::runtime::tests::thread_context(&process, &slot.thread)
            .unwrap()
            .state
            .registers
            .x[0],
        0
    );
    assert!(slot.identity.exited().is_signaled());
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        0
    );
}

#[test]
fn self_termination_callers_keep_distinct_caller_contexts() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let caps = [7 | (63 << 4) | (3 << 24)];
    let owner = crate::test_support::process(
        tests::prepared_instructions(
            7,
            0x2000,
            44,
            0,
            &caps,
            &[0xd40003c1, 0xd4000f61, 0xd4000141],
        ),
        ProcessConfig {
            thread_limit: 4,
            ..tests::config()
        },
    )
    .unwrap();
    owner.set_execution_paused(true).unwrap();
    owner.start().unwrap();
    let process = owner.backing();
    let entry = process.memory().unwrap().entrypoint();
    let first = process.running.lock().unwrap().slots[&process.main_thread_id()].clone();
    let handle = process.create_thread(entry, 0, 0, 44, 1).unwrap();
    let second = process
        .handles
        .lock()
        .unwrap()
        .get_typed::<ThreadSlot>(handle)
        .unwrap();
    process.start_thread(second.clone()).unwrap();
    for _ in 0..2 {
        process.create_thread(entry, 0, 0, 44, 2).unwrap();
    }
    let target = process
        .handles
        .lock()
        .unwrap()
        .insert(process.identity())
        .unwrap();
    let (entered, observation) = mpsc::channel();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let counter_release = release.clone();
    process.kernel.set_guest_counter(Some(Arc::new(move || {
        let caller = current::current().unwrap();
        entered
            .send((
                caller.slot.identity.id,
                std::thread::current().id(),
                caller.process.identity.id,
            ))
            .unwrap();
        let (ready, changed) = &*counter_release;
        let ready = ready.lock().unwrap();
        let (ready, _) = changed
            .wait_timeout_while(ready, Duration::from_secs(5), |ready| !*ready)
            .unwrap();
        assert!(*ready, "entry gates were not released");
        u64::from(target)
    })));
    process.set_execution_paused(false).unwrap();
    let entered = [
        observation.recv_timeout(Duration::from_secs(2)),
        observation.recv_timeout(Duration::from_secs(2)),
    ];
    let cpu = process.cpu_owner.lock().unwrap();
    {
        let (ready, changed) = &*release;
        *ready.lock().unwrap() = true;
        changed.notify_all();
    }
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while process.resources.thread_count() != 2 && std::time::Instant::now() < deadline {
        std::thread::yield_now();
    }
    let count_at_entry = process.resources.thread_count();
    drop(cpu);
    let shutdown = owner.shutdown();
    let mut entered: Vec<_> = entered.into_iter().map(Result::unwrap).collect();
    entered.sort_by_key(|(id, _, _)| *id);
    assert_eq!(count_at_entry, 2);
    assert_eq!(
        [entered[0].0, entered[1].0],
        [first.identity.id, second.identity.id]
    );
    assert_ne!(entered[0].1, entered[1].1);
    assert!(
        entered
            .iter()
            .all(|(_, _, pid)| *pid == process.identity.id)
    );
    shutdown.unwrap();
}

/// Counts the spinner's counter reads, one per loop iteration.
struct Progress(AtomicU64);
#[expect(
    unsafe_code,
    reason = "the test certifies its counter source for generated-code calls"
)]
// SAFETY: test counters never change FP controls; a failed assertion
// aborts at the native boundary instead of unwinding through it.
unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Progress {}
impl jinnxd_cpu::guest::SystemRegisterSource for Progress {
    fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
        Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
    }
    fn counter(&self) -> u64 {
        self.0.fetch_add(1, Ordering::AcqRel) + 1
    }
    fn frequency(&self) -> u64 {
        19_200_000
    }
}

/// A process whose main thread is suspended at its exit call and whose
/// second thread spins in native code on `mrs x1, cntpct_el0;
/// add x0, x0, #1; b` at the entry point, so X0 counts the counter reads.
struct Spinning {
    registry: crate::ProcessRegistry,
    pid: u64,
    process: Arc<Process>,
    progress: Arc<Progress>,
    spinner: Arc<ThreadSlot>,
    main: ThreadId,
    entry: u64,
}
impl Spinning {
    fn start() -> Self {
        let mut registry = crate::test_support::registry(0x2000000).unwrap();
        let memory = tests::prepared_instructions(
            7,
            0x2000,
            44,
            2,
            &[7 | (63 << 4) | (3 << 24)],
            &[0xd53be041, 0x91000400, 0x17fffffe, 0xd40000e1],
        );
        let pid = registry
            .create_application(memory, tests::config())
            .unwrap();
        let process = registry.process(pid).unwrap();
        let progress = Arc::new(Progress(AtomicU64::new(0)));
        process
            .configure_execution(
                ProcessExecutionEnvironment {
                    system: progress.clone(),
                    stop: Arc::new(AtomicBool::new(false)),
                    notify: None,
                    gpu_ready: None,
                },
                false,
            )
            .unwrap();
        process.set_execution_paused(true).unwrap();
        process.start().unwrap();
        let main = process.main_thread_id();
        process
            .scheduler
            .lock()
            .unwrap()
            .suspend(main, crate::PauseReason::Thread)
            .unwrap();
        let entry = process.memory().unwrap().entrypoint();
        crate::runtime::tests::thread_context(
            &process,
            &process.running.lock().unwrap().slots[&main].thread,
        )
        .unwrap()
        .state
        .pc = entry + 12;
        let handle = process.create_thread(entry, 0, 0, 44, 0).unwrap();
        let spinner = process
            .handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(handle)
            .unwrap();
        process.start_thread(spinner.clone()).unwrap();
        process.set_execution_paused(false).unwrap();
        tests::wait_until(|| progress.0.load(Ordering::Acquire) >= 2);
        Self {
            registry,
            pid,
            process,
            progress,
            spinner,
            main,
            entry,
        }
    }
    /// Resumes the main thread, which exits the process, and waits for every
    /// native thread to finish.
    fn exit(&self) {
        self.process
            .scheduler
            .lock()
            .unwrap()
            .resume(self.main, crate::PauseReason::Thread)
            .unwrap();
        tests::wait_native(&self.process);
    }
    fn shutdown(mut self) {
        let owner = self.registry.remove(self.pid).unwrap();
        owner.shutdown().unwrap();
    }
}

#[test]
fn inline_process_exit_stops_another_core_running_native_code() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let spinning = Spinning::start();
    let spinning_before_exit = !crate::runtime::tests::native_thread_finished(&spinning.spinner);
    spinning.exit();
    let reads = spinning.progress.0.load(Ordering::Acquire);
    let process = spinning.process.clone();
    let spinner = spinning.spinner.clone();
    spinning.shutdown();
    assert!(spinning_before_exit);
    assert!(process.halt().is_none());
    assert!(spinner.identity.exited().is_signaled());
    assert_eq!(
        process
            .resources
            .resource_limit
            .values(Resource::Thread)
            .current,
        0
    );
    assert!(reads >= 2);
}

/// GetThreadContext3 reads a paused thread's context: the thread parks at a
/// poll of its loop, which must leave every guest register and the PC there.
#[test]
fn paused_thread_context_holds_its_registers() {
    let _native_fault_slots = crate::test_support::lease_native_fault_slots();
    let spinning = Spinning::start();
    let id = spinning.spinner.identity.id;
    spinning
        .process
        .scheduler
        .lock()
        .unwrap()
        .set_activity(id, true)
        .unwrap();
    tests::wait_until(|| {
        spinning
            .process
            .scheduler
            .lock()
            .unwrap()
            .activity_is_complete(id)
            .unwrap()
            && spinning.spinner.identity.scheduling.is_halted()
    });
    let reads = spinning.progress.0.load(Ordering::Acquire);
    let (adds, pc) = {
        let context =
            crate::runtime::tests::thread_context(&spinning.process, &spinning.spinner.thread)
                .unwrap();
        (context.state.registers.x[0], context.state.pc)
    };
    spinning
        .process
        .scheduler
        .lock()
        .unwrap()
        .set_activity(id, false)
        .unwrap();
    spinning.exit();
    let entry = spinning.entry;
    spinning.shutdown();
    // The thread parks at the loop's back-edge poll (the branch at entry + 8),
    // after each iteration has read the counter and incremented X0.
    assert_eq!((pc, adds), (entry + 8, reads));
}
