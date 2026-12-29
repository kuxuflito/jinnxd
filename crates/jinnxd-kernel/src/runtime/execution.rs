use super::*;
use crate::svc::{decode, exists_for};
use jinnxd_cpu::guest::{GuestEvent, SystemRegisterSource};

pub(crate) struct ThreadEntry {
    pub facade: HostFacade,
}
#[derive(Default)]
pub(crate) struct NativeThread {
    pub started: bool,
    pub handle: Option<std::thread::JoinHandle<()>>,
}
/// The native callback side of a hosted thread, which runs its SVCs and exit.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum HostFacade {
    /// No `HostedThread` has attached yet.
    Unattached,
    /// A `HostedThread` owns the thread; its callback exits the thread.
    Attached,
    /// No callback will run the thread: its native thread could not start, or
    /// termination exited the thread before a facade attached.
    Abandoned,
}
/// Stable guest state and native ownership remain attached through logical exit.
pub struct ThreadSlot {
    references: crate::KernelReferences,
    pub identity: Arc<ThreadIdentity>,
    pub(crate) entry: Mutex<ThreadEntry>,
    pub(crate) thread: Arc<Thread>,
    pub(crate) native: Mutex<NativeThread>,
    pub(crate) closed: AtomicBool,
    pub(crate) hosted: AtomicBool,
    reservation: Mutex<Option<Arc<crate::ResourceReservation>>>,
    owner_reference: Mutex<Option<crate::KernelReference>>,
    kernel: std::sync::Weak<crate::KernelRegistry>,
    scheduler: std::sync::Weak<crate::SchedulerLock>,
    pub(super) owner: Arc<ProcessIdentity>,
}
impl ThreadSlot {
    pub(crate) fn new(
        thread: Thread,
        kernel: &Arc<crate::KernelRegistry>,
        owner: &Arc<ProcessIdentity>,
    ) -> Arc<Self> {
        Arc::new(Self {
            references: crate::KernelReferences::new(),
            reservation: Mutex::new(Some(thread.identity.take_reservation())),
            owner_reference: Mutex::new(Some(crate::KernelReference::retain(owner.clone()))),
            kernel: Arc::downgrade(kernel),
            scheduler: Arc::downgrade(&kernel.scheduler),
            identity: thread.identity.clone(),
            owner: owner.clone(),
            entry: Mutex::new(ThreadEntry {
                facade: HostFacade::Unattached,
            }),
            thread: Arc::new(thread),
            native: Mutex::new(NativeThread::default()),
            closed: AtomicBool::new(false),
            hosted: AtomicBool::new(false),
        })
    }
}

impl crate::CountedObject for ThreadSlot {
    fn references(&self) -> &crate::KernelReferences {
        &self.references
    }
    fn retire(
        &self,
        context: &crate::references::RetirementContext,
    ) -> crate::references::RetirementResult {
        let detached = match self.identity.resources.detach_thread_node(self.identity.id) {
            Ok(detached) => detached,
            Err(error) => {
                return Err(
                    self.retirement_failure(ownership::ThreadRetirementError::Preparation(error))
                );
            }
        };
        if !detached {
            return Err(crate::KernelRetirementFault::ProcessListNode {
                thread_id: self.identity.id.0,
            });
        }
        if let Some(scheduler) = self.scheduler.upgrade()
            && let Err(error) = scheduler.lock().unwrap().retire(self.identity.id)
            && !matches!(
                error,
                crate::SchedulerError::Kernel(KernelError::InvalidHandle)
            )
        {
            return Err(self.retirement_failure(ownership::ThreadRetirementError::Scheduler(error)));
        }
        let terminate = self.identity.resources.finish_thread_retirement();
        let tail = super::retirement::ThreadRetirementTail::new(
            self.reservation.lock().unwrap().take(),
            self.owner_reference.lock().unwrap().take(),
        );
        // The last thread's retirement starts its process's termination. A
        // termination another caller already admitted reports its own faults,
        // so this retirement then releases the thread's charge and owner
        // reference whether its exit finishes before or after such a fault.
        if terminate && let Some(kernel) = self.kernel.upgrade() {
            match kernel.begin_termination_with_context(
                self.owner.clone(),
                super::TerminationRequest::LastThread,
                context,
            ) {
                Ok(()) | Err(ProcessError::Kernel(_)) => {}
                Err(error) => {
                    tail.abandon();
                    return Err(crate::KernelRetirementFault::Process(error));
                }
            }
        }
        tail.finish(context)
    }
    fn retain_retirement_backing(&self, object: Arc<dyn crate::CountedObject>) {
        if let Some(kernel) = self.kernel.upgrade() {
            kernel.retirement_owner.retain_backing(object);
        } else {
            drop(object);
        }
    }
}
impl ThreadSlot {
    fn retirement_failure(
        &self,
        error: ownership::ThreadRetirementError,
    ) -> crate::KernelRetirementFault {
        crate::KernelRetirementFault::Thread(ThreadRetirementFault {
            error,
            _resources: self.identity.resources.clone(),
            charge: self.reservation.lock().unwrap().take().unwrap(),
            owner_reference: self.owner_reference.lock().unwrap().take(),
        })
    }
}
impl Drop for ThreadSlot {
    fn drop(&mut self) {
        // An unretired kernel owner can outlive all safe native backing, as with
        // orphaned IPC queue references. Backing disposal adds no kernel release.
        if let Some(reservation) = self.reservation.get_mut().unwrap().take() {
            reservation.abandon();
        }
        if let Some(owner) = self.owner_reference.get_mut().unwrap().take() {
            owner.abandon();
        }
        // The last native backing release also expires its weak registration.
        if let Some(process) = self
            .owner
            .execution
            .get()
            .and_then(std::sync::Weak::upgrade)
        {
            process.reclaim_expired_thread(self);
        }
        self.owner.event.notify();
    }
}

pub(super) struct KernelClock {
    pub(super) wake: crate::SchedulerWake,
    pub(super) platform: crate::GuestPlatform,
}
#[cfg(target_arch = "x86_64")]
#[expect(
    unsafe_code,
    reason = "the kernel clock certifies its counter callback for generated-code calls"
)]
// SAFETY: Counter sampling uses fixed-size atomics, `HostInstant::now` (no panic or
// floating point, by its contract) and bounded integer arithmetic; frequency is
// constant. Neither path panics or changes FP control.
unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for KernelClock {}
impl SystemRegisterSource for KernelClock {
    #[cfg(target_arch = "x86_64")]
    fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
        Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
    }
    fn counter(&self) -> u64 {
        self.platform.nanoseconds_to_ticks(self.wake.elapsed_ns())
    }
    fn frequency(&self) -> u64 {
        self.platform.counter_frequency()
    }
}

impl Process {
    pub(super) fn activate_cpu(&self) -> std::io::Result<Arc<CpuEngine>> {
        let mut owner = self.cpu_owner.lock().unwrap();
        let cpu = owner
            .engine
            .as_ref()
            .expect("guest Start retains its CPU engine")
            .clone();
        if !owner.workers_started {
            cpu.activate_workers()?;
            owner.workers_started = true;
        } else if cpu.is_shutdown() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "CPU engine is closed",
            ));
        }
        Ok(cpu)
    }
    pub(crate) fn poll_scheduler_fault(&self) {
        if !self.scheduler.wake().has_faults() {
            return;
        }
        let mut scheduler = self.scheduler.lock().unwrap();
        if let Err(error) = scheduler.take_fault(self.identity.id) {
            drop(self.halt_scheduler_fault(error));
        }
    }
    pub(crate) fn halt_scheduler_fault(&self, error: crate::SchedulerError) -> Arc<ProcessHalt> {
        let halt = self.halt.select(Arc::new(ProcessHalt::Scheduler(error)));
        self.execution_stop.store(true, Ordering::Release);
        *self.teardown_stopped.lock().unwrap() = true;
        let slots = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect::<Vec<_>>();
        for slot in slots {
            slot.identity.control.request_interrupt();
            slot.identity.scheduling.event.set();
        }
        halt
    }
    pub(crate) fn start_guest_native(&self, slot: Arc<ThreadSlot>) -> Result<(), ProcessError> {
        let _start = self.native_start.lock().unwrap();
        if self.execution_stopping() {
            return Err(KernelError::ThreadTerminating.into());
        }
        {
            let mut native = slot.native.lock().unwrap();
            if native.started {
                return Err(KernelError::InvalidState.into());
            }
            native.started = true;
        }
        let process = self
            .identity
            .execution
            .get()
            .and_then(std::sync::Weak::upgrade)
            .expect("execution owner is installed before Start");
        self.native_threads
            .lock()
            .unwrap()
            .insert(slot.identity.id, slot.clone());
        let thread_slot = slot.clone();
        let spawned = std::thread::Builder::new()
            .name(format!("guest-thread-{}", slot.identity.id.0))
            .spawn(move || {
                struct Completion<'a> {
                    context: &'a crate::thread::SchedulingContext,
                    published: bool,
                }
                impl Completion<'_> {
                    fn publish(&mut self) {
                        if !self.published {
                            self.published = true;
                            self.context.finish();
                        }
                    }
                }
                impl Drop for Completion<'_> {
                    fn drop(&mut self) {
                        self.publish();
                    }
                }
                let mut completion = Completion {
                    context: &thread_slot.identity.scheduling,
                    published: false,
                };
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let _binding =
                        super::current::CurrentBinding::enter(process.clone(), thread_slot.clone());
                    process.guest_thread_loop(&thread_slot);
                    process.finish_guest_native(&thread_slot);
                }));
                if result.is_err() {
                    process.execution_stop.store(true, Ordering::Release);
                    *process
                        .teardown_stopped
                        .lock()
                        .unwrap_or_else(|error| error.into_inner()) = true;
                    let halt = process
                        .halt
                        .select_after_panic(Arc::new(ProcessHalt::NativeThreadPanicked));
                    // A panicking kernel tail is never replayed. Stop controls
                    // without entering potentially poisoned scheduler metadata.
                    let slots: Vec<_> = process
                        .threads
                        .lock()
                        .unwrap_or_else(|error| error.into_inner())
                        .values()
                        .filter_map(std::sync::Weak::upgrade)
                        .collect();
                    for slot in slots {
                        slot.identity.control.stop();
                        slot.identity.scheduling.event.set();
                    }
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if !process.halt_notified.swap(true, Ordering::AcqRel) {
                            process.notify_execution(ProcessNotification::Halted {
                                process_id: process.identity.id,
                                halt,
                            });
                        }
                    }))
                    .is_err()
                    {
                        log::error!(target: "Cpu", "Guest halt notification panicked");
                    }
                }
                completion.publish();
                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    process.identity.event.notify()
                }))
                .is_err()
                {
                    log::error!(target: "Cpu", "Native completion notification panicked");
                }
            });
        match spawned {
            Ok(handle) => slot.native.lock().unwrap().handle = Some(handle),
            Err(error) => {
                self.native_threads
                    .lock()
                    .unwrap()
                    .remove(&slot.identity.id);
                slot.identity.scheduling.finish();
                return Err(ProcessError::Host(error));
            }
        }
        if self.execution_stopping() {
            slot.identity.scheduling.event.set();
        }
        Ok(())
    }
    #[expect(
        unsafe_code,
        reason = "the bound native caller owns the architectural cell through synchronous callbacks"
    )]
    fn guest_thread_loop(&self, slot: &Arc<ThreadSlot>) {
        let scheduling = &slot.identity.scheduling;
        scheduling.event.wait();
        if self.execution_stopping() || !scheduling.is_owned() {
            return;
        }
        scheduling.resume();
        let thread = &slot.thread;
        let environment = self.environment.lock().unwrap().clone();
        // The shader cache is loaded before guest code runs.
        if let Some(gpu) = &environment.gpu_ready {
            gpu.wait(|| self.execution_stopping() || slot.identity.control.is_stopped());
            if self.execution_stopping() || slot.identity.control.is_stopped() {
                return;
            }
        }
        let cpu = match self.activate_cpu() {
            Ok(cpu) => cpu,
            Err(error) => {
                drop(
                    self.halt
                        .replace(Arc::new(ProcessHalt::Svc(crate::SvcFault::Process(
                            ProcessError::Host(error),
                        )))),
                );
                return;
            }
        };
        loop {
            if self.execution_stopping()
                || slot.identity.control.is_stopped()
                || self.halt.is_present()
            {
                break;
            }
            let memory = self.resources.memory.lease_view(&thread.identity.control);
            let callbacks = jinnxd_cpu::guest::NativeKernelCallbacks::new(self);
            // SAFETY: This bound native owner retains its slot, the sole raw
            // architectural cell and all callback inputs through the invocation.
            // No Rust reference to that cell spans generated code or callbacks.
            let exit = unsafe {
                cpu.run_until_interrupt_raw_with_memory_and_system_source(
                    thread.context.as_ptr(),
                    &memory,
                    &*environment.system,
                    &callbacks,
                )
            };
            if callbacks.panicked() {
                self.halt
                    .select(Arc::new(ProcessHalt::NativeThreadPanicked));
                *self.teardown_stopped.lock().unwrap() = true;
                self.execution_stop.store(true, Ordering::Release);
                break;
            }
            // A callback can finish ExitThread and return Stop after its own
            // post-syscall work. Do not process that stop a second time. Other
            // exits, especially a selected CPU fault, require handling.
            if matches!(&exit, ExecutionExit::Stopped)
                && (self.execution_stopping() || slot.identity.control.is_stopped())
            {
                break;
            }
            self.handle_guest_exit(thread, exit);
        }
    }
    fn finish_guest_native(&self, slot: &Arc<ThreadSlot>) {
        let halt = self.halt.lock().unwrap().clone();
        if halt.is_none() {
            let started = self
                .scheduler
                .lock()
                .unwrap()
                .thread(slot.identity.id)
                .is_ok_and(|thread| {
                    thread.status != crate::ThreadStatus::Initialized
                        && thread.status != crate::ThreadStatus::Exited
                });
            if started {
                self.exit_thread_with_identity(slot.identity.id, Some(slot.identity.clone()));
            }
        } else {
            self.stop_execution();
            slot.identity.control.stop();
            let mut scheduler = self.scheduler.lock().unwrap();
            let mut displaced = None;
            if scheduler.thread(slot.identity.id).is_ok()
                && let Err(error) =
                    scheduler.suspend(slot.identity.id, crate::PauseReason::Backtrace)
            {
                displaced = self.halt.replace(Arc::new(ProcessHalt::Scheduler(error)));
            }
            drop(scheduler);
            drop(displaced);
        }
        if let Some(halt) = halt
            && !self.halt_notified.swap(true, Ordering::AcqRel)
        {
            self.notify_execution(ProcessNotification::Halted {
                process_id: self.identity.id,
                halt,
            });
        }
    }
    #[expect(
        unsafe_code,
        reason = "the bound native caller owns the architectural cell through synchronous callbacks"
    )]
    pub(super) fn handle_guest_exit(&self, thread: &Thread, exit: ExecutionExit) {
        let stepped = matches!(&exit, ExecutionExit::StepComplete { .. })
            && self.debugger_step_matches(thread.id);
        let mut debug_stop_published = false;
        match exit {
            ExecutionExit::HostReturn | ExecutionExit::Budget => return,
            ExecutionExit::Stopped | ExecutionExit::Shutdown => thread.identity.control.stop(),
            ExecutionExit::Interrupted => {
                self.pin_at_kernel_boundary(thread);
            }
            ExecutionExit::StepComplete { event: None } => {}
            // Cached native code enters here synchronously through its callback.
            // A single-step or exact bounded companion returns its trap to this
            // same native owner after relinquishing the generated invocation.
            ExecutionExit::Event(GuestEvent::SupervisorCall { address, immediate })
            | ExecutionExit::StepComplete {
                event: Some(GuestEvent::SupervisorCall { address, immediate }),
            } => {
                if !self.pin_at_kernel_boundary(thread) {
                    return;
                }
                // SAFETY: The owning callback has exclusive access; this
                // register borrow ends before dispatch enters the kernel.
                let call = unsafe {
                    thread
                        .context
                        .with(|context| decode(immediate, &context.state))
                };
                let target = self.scheduler.platform().target();
                match call {
                    Ok(call) if exists_for(target, immediate) => {
                        let signature = call.signature();
                        let outcome = self.dispatch_svc(thread, call);
                        self.complete_svc(thread, signature, outcome);
                    }
                    _ => drop(
                        self.halt
                            .replace(Arc::new(ProcessHalt::UnsupportedSvc { address, immediate })),
                    ),
                }
            }
            ExecutionExit::Event(GuestEvent::InvalidateCacheLine { .. })
            | ExecutionExit::StepComplete {
                event: Some(GuestEvent::InvalidateCacheLine { .. }),
            } => {}
            ExecutionExit::Event(GuestEvent::Breakpoint { address, .. })
            | ExecutionExit::StepComplete {
                event: Some(GuestEvent::Breakpoint { address, .. }),
            } if self.debugger_enabled() => {
                // SAFETY: Only the native owner writes its trap address.
                unsafe { thread.context.with(|context| context.state.pc = address) };
                if let Err(error) = self.debug_execution_stopped(thread.id, stepped) {
                    self.halt_scheduler_error(error);
                }
                debug_stop_published = true;
            }
            exit => drop(self.halt.replace(Arc::new(ProcessHalt::Cpu(exit)))),
        }
        if stepped
            && !debug_stop_published
            && !self.halt.is_present()
            && let Err(error) = self.debug_execution_stopped(thread.id, true)
        {
            self.halt_scheduler_error(error);
        }
        if !self.halt.is_present() {
            self.post_syscall(thread);
        }
    }
    fn halt_scheduler_error(&self, error: ProcessError) {
        let error = match error {
            ProcessError::Scheduler(error) => error,
            ProcessError::Kernel(error) => crate::SchedulerError::Kernel(error),
            _ => unreachable!("debug stop only changes scheduling"),
        };
        drop(self.halt.replace(Arc::new(ProcessHalt::Scheduler(error))));
    }
    fn pin_at_kernel_boundary(&self, thread: &Thread) -> bool {
        let core = thread
            .identity
            .scheduling
            .current_core
            .load(Ordering::Acquire)
            .max(0) as usize;
        match self.pin_for_user_scheduling(thread, core) {
            Ok(()) => true,
            Err(error) => {
                drop(
                    self.halt
                        .replace(Arc::new(ProcessHalt::Svc(crate::SvcFault::Process(error)))),
                );
                false
            }
        }
    }
}

impl jinnxd_cpu::guest::NativeEventHandler for Process {
    fn handle_guest_event(&self, event: GuestEvent) -> jinnxd_cpu::guest::NativeCallbackResult {
        use jinnxd_cpu::guest::NativeCallbackResult::{Continue, Stop};
        let Some(caller) =
            super::current::current().filter(|caller| std::ptr::eq(self, &*caller.process))
        else {
            return Stop;
        };
        if let GuestEvent::InvalidateCacheLine { address } = event {
            let cpu = self.cpu_owner.lock().unwrap().engine.clone();
            if let Some(cpu) = cpu {
                cpu.invalidate(address, jinnxd_cpu::DCZ_SIZE_IN_BYTES);
            }
        } else {
            self.handle_guest_exit(&caller.slot.thread, ExecutionExit::Event(event));
        }
        if self.execution_stopping()
            || caller.slot.identity.control.is_stopped()
            || self.halt().is_some()
        {
            Stop
        } else {
            Continue
        }
    }

    fn synchronize(&self) -> jinnxd_cpu::guest::NativeCallbackResult {
        use jinnxd_cpu::guest::NativeCallbackResult::{Continue, Stop};
        let Some(caller) =
            super::current::current().filter(|caller| std::ptr::eq(self, &*caller.process))
        else {
            return Stop;
        };
        if !self.execution_stopping()
            && !caller.slot.identity.control.is_stopped()
            && self.pin_at_kernel_boundary(&caller.slot.thread)
        {
            self.post_syscall(&caller.slot.thread);
        }
        if self.execution_stopping()
            || caller.slot.identity.control.is_stopped()
            || self.halt().is_some()
        {
            Stop
        } else {
            Continue
        }
    }
}
