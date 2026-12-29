use super::*;
use crate::svc::{Signature, SvcCall, SvcOutcome, SvcReply};

pub enum HostedThreadError {
    Kernel(KernelError),
    Process(ProcessError),
    Halted(Arc<Process>),
    Terminated,
}
impl fmt::Debug for HostedThreadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Kernel(error) => f.debug_tuple("Kernel").field(error).finish(),
            Self::Process(error) => f.debug_tuple("Process").field(error).finish(),
            Self::Halted(_) => f.write_str("Halted"),
            Self::Terminated => f.write_str("Terminated"),
        }
    }
}
impl fmt::Display for HostedThreadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Kernel(error) => write!(f, "hosted call returned {:#x}", error.result_code()),
            Self::Process(error) => error.fmt(f),
            Self::Halted(_) => f.write_str("hosted process halted"),
            Self::Terminated => f.write_str("hosted callback has terminated"),
        }
    }
}
impl std::error::Error for HostedThreadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Process(error) => Some(error),
            _ => None,
        }
    }
}
impl From<KernelError> for HostedThreadError {
    fn from(error: KernelError) -> Self {
        Self::Kernel(error)
    }
}
impl From<ProcessError> for HostedThreadError {
    fn from(error: ProcessError) -> Self {
        Self::Process(error)
    }
}

impl Process {
    pub(crate) fn publish_hosted_callback_return(&self, failed: bool) {
        self.hosted_callback_failed.store(failed, Ordering::Relaxed);
        self.hosted_callback_returned.store(true, Ordering::Release);
        // Body return cannot run the kernel Exit tail or own the native result.
        self.identity.event.notify();
        let slots: Vec<_> = self
            .threads
            .lock()
            .unwrap()
            .values()
            .filter_map(std::sync::Weak::upgrade)
            .collect();
        for slot in slots {
            slot.identity.scheduling.event.set();
        }
    }
    pub(crate) fn check_hosted_callback_liveness(&self) -> Result<(), ProcessError> {
        if !self.hosted_callback_returned.load(Ordering::Acquire) {
            return Ok(());
        }
        if self.hosted_callback_failed.load(Ordering::Relaxed) {
            return Err(ProcessError::HostedCallbackFailed {
                process_id: self.identity.id,
            });
        }
        let id = self.main_thread_id();
        if self
            .scheduler
            .lock()
            .unwrap()
            .thread(id)
            .is_ok_and(|thread| thread.status != crate::ThreadStatus::Exited)
        {
            return Err(ProcessError::HostedCallbackReturnedWithoutExit {
                process_id: self.identity.id,
                thread_id: id,
            });
        }
        Ok(())
    }
}

/// A custom HLE callback runs on its native caller, outside virtual-core queues.
pub struct HostedThread {
    pub(super) process: Arc<Process>,
    pub(super) slot: Arc<ThreadSlot>,
    context: crate::ipc::IpcThreadContext,
    wake: crate::SchedulerWake,
    finished: bool,
}
#[derive(Clone)]
pub struct HostedRetirementCaller {
    process: std::sync::Weak<Process>,
    context: crate::RetirementContext,
    native_thread: std::thread::ThreadId,
}
impl HostedRetirementCaller {
    fn process(&self) -> Result<Arc<Process>, HostedThreadError> {
        if self.native_thread != std::thread::current().id() {
            return Err(KernelError::InvalidState.into());
        }
        self.process.upgrade().ok_or(HostedThreadError::Terminated)
    }
    pub fn release(
        &self,
        owner: crate::references::OwnedObject,
    ) -> Result<crate::references::RetirementResult, HostedThreadError> {
        let process = self.process()?;
        if process.halt().is_some() {
            return Err(HostedThreadError::Halted(process));
        }
        Ok(owner.release(&self.context))
    }
    pub(super) fn current_thread(
        &self,
        receiver: &crate::ipc::IpcThreadContext,
    ) -> Result<HostedThread, HostedThreadError> {
        let invalid = || HostedThreadError::Kernel(KernelError::InvalidState);
        let process = self.process()?;
        let active = current_retirement_caller().ok_or_else(invalid)?;
        let caller = self.context.caller().ok_or_else(invalid)?;
        let active_caller = active.context.caller().ok_or_else(invalid)?;
        let receiver_process = receiver
            .process
            .process_object
            .clone()
            .downcast::<ProcessIdentity>()
            .map_err(|_| invalid())?;
        let receiver_thread = receiver
            .thread_object
            .clone()
            .downcast::<ThreadSlot>()
            .map_err(|_| invalid())?;
        if !std::sync::Weak::ptr_eq(&self.process, &active.process)
            || !Arc::ptr_eq(&caller.thread, &active_caller.thread)
            || !Arc::ptr_eq(&caller.process, &receiver_process)
            || !Arc::ptr_eq(&caller.thread, &receiver_thread)
            || receiver.thread_id != caller.thread.identity.id.0
            || receiver.process.process_id != caller.process.id
            || caller.thread.entry.lock().unwrap().facade != HostFacade::Attached
        {
            return Err(invalid());
        }
        let wake = process.scheduler.wake().clone();
        Ok(HostedThread {
            process,
            slot: caller.thread.clone(),
            context: receiver.clone(),
            wake,
            finished: false,
        })
    }
    pub(crate) fn break_current(
        &self,
        receiver: &crate::ipc::IpcThreadContext,
        reason: u64,
    ) -> Result<(), HostedThreadError> {
        self.current_thread(receiver)?
            .call(SvcCall::Break { reason })
            .map(|_| ())
    }
    pub(crate) fn sleep_current(
        &self,
        receiver: &crate::ipc::IpcThreadContext,
        timeout: i64,
    ) -> Result<(), HostedThreadError> {
        self.current_thread(receiver)?
            .call(SvcCall::SleepThread { timeout })
            .map(|_| ())
    }
}
thread_local! {
    static HOSTED_CALLER: std::cell::RefCell<Option<HostedRetirementCaller>> = const { std::cell::RefCell::new(None) };
}
// Hosted bodies have no initial thread-start wait, so they serialize quiescence with
// scheduler-held context readers.
pub struct HostedCallbackGuard {
    scheduler: Arc<crate::SchedulerLock>,
    scheduling: Arc<crate::thread::SchedulingContext>,
    event: Arc<crate::wake::ProcessEvent>,
    _binding: super::current::CurrentBinding,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}
impl Drop for HostedCallbackGuard {
    fn drop(&mut self) {
        self.scheduler.halt_hosted_body(&self.scheduling);
        self.event.notify();
        HOSTED_CALLER.set(None);
    }
}
pub fn current_retirement_caller() -> Option<HostedRetirementCaller> {
    HOSTED_CALLER.with(|caller| caller.borrow().clone())
}
impl HostedThread {
    /// A callback racing process termination may have no facade to attach.
    pub fn attach_for_callback(
        process: Arc<Process>,
        id: ThreadId,
    ) -> Result<Option<Self>, ProcessError> {
        match Self::attach(process.clone(), id) {
            Ok(thread) => Ok(Some(thread)),
            Err(ProcessError::Kernel(KernelError::InvalidState | KernelError::InvalidHandle))
                if matches!(
                    process.status(),
                    ProcessStatus::Exiting | ProcessStatus::Exited
                ) =>
            {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
    pub fn attach(process: Arc<Process>, id: ThreadId) -> Result<Self, ProcessError> {
        let slot = process
            .threads
            .lock()
            .unwrap()
            .get(&id)
            .and_then(std::sync::Weak::upgrade)
            .ok_or(KernelError::InvalidHandle)?;
        if !slot.hosted.load(Ordering::Acquire) || slot.closed.load(Ordering::Acquire) {
            return Err(KernelError::InvalidState.into());
        }
        let context = process.ipc_thread_context(&slot.thread)?;
        {
            let mut entry = slot.entry.lock().unwrap();
            if entry.facade != HostFacade::Unattached {
                return Err(KernelError::InvalidState.into());
            }
            entry.facade = HostFacade::Attached;
        }
        let wake = process.scheduler.wake().clone();
        Ok(Self {
            process,
            slot,
            context,
            wake,
            finished: false,
        })
    }
    pub fn ipc_context(&self) -> &crate::ipc::IpcThreadContext {
        &self.context
    }
    pub fn wake_handle(&self) -> crate::SchedulerWake {
        self.wake.clone()
    }
    /// Binds this native callback for its complete body, including finish.
    /// All facade operations run inside this guard on the same native caller.
    pub fn enter_callback(&self) -> HostedCallbackGuard {
        HOSTED_CALLER.with_borrow(|caller| {
            assert!(caller.is_none(), "hosted callback bodies cannot nest");
        });
        HOSTED_CALLER.set(Some(self.retirement_caller()));
        let guard = HostedCallbackGuard {
            scheduler: self.process.scheduler.clone(),
            scheduling: self.slot.identity.scheduling.clone(),
            event: self.process.identity.event.clone(),
            _binding: super::current::CurrentBinding::enter(
                self.process.clone(),
                self.slot.clone(),
            ),
            _thread_bound: std::marker::PhantomData,
        };
        guard.scheduler.resume_hosted_body(&guard.scheduling);
        guard
    }

    pub fn retirement_caller(&self) -> HostedRetirementCaller {
        HostedRetirementCaller {
            process: Arc::downgrade(&self.process),
            context: self.exit_context(),
            native_thread: std::thread::current().id(),
        }
    }
    fn exit_context(&self) -> crate::RetirementContext {
        crate::RetirementContext::guest(crate::RetirementCaller {
            thread: self.slot.clone(),
            process: self.process.identity.clone(),
            core: self
                .slot
                .identity
                .scheduling
                .current_core
                .load(Ordering::Acquire),
        })
    }
    pub fn call(&mut self, call: SvcCall) -> Result<SvcReply, HostedThreadError> {
        self.call_operation(call.signature(), |process, thread| {
            process.dispatch_svc(thread, call)
        })
    }
    pub(crate) fn wait_handles(
        &mut self,
        handles: &[u32],
        timeout: i64,
    ) -> Result<SvcReply, HostedThreadError> {
        let signature = SvcCall::WaitSynchronization {
            handles_ptr: 0,
            handles_count: 0,
            timeout,
        }
        .signature();
        self.call_operation(signature, |process, thread| {
            process.svc_wait_synchronization_handles(thread, handles, timeout)
        })
    }
    pub fn reply_and_receive_handles(
        &mut self,
        handles: &[u32],
        reply_target: i32,
        timeout: i64,
    ) -> Result<SvcReply, HostedThreadError> {
        let signature = SvcCall::ReplyAndReceive {
            handles_ptr: 0,
            handles_count: 0,
            reply_target_handle: reply_target,
            timeout,
        }
        .signature();
        self.call_operation(signature, |process, thread| {
            process.svc_reply_receive_handles(thread, handles, reply_target, timeout)
        })
    }
    fn call_operation(
        &mut self,
        signature: Signature,
        operation: impl FnOnce(&Process, &Thread) -> SvcOutcome,
    ) -> Result<SvcReply, HostedThreadError> {
        if self.finished || self.slot.closed.load(Ordering::Acquire) {
            return Err(HostedThreadError::Terminated);
        }

        if self.process.halt().is_some() {
            return Err(HostedThreadError::Halted(self.process.clone()));
        }
        if !self.running() || self.process.execution_stopping() {
            return Err(HostedThreadError::Terminated);
        }
        let thread = &self.slot.thread;
        let outcome = operation(&self.process, thread);
        let reply = self.process.svc_reply(thread, outcome);
        if self.process.halt().is_some() {
            return Err(HostedThreadError::Halted(self.process.clone()));
        }
        reply
            .map(|reply| signature.native_reply(reply))
            .ok_or(HostedThreadError::Terminated)
    }
    pub fn running(&self) -> bool {
        !self.slot.identity.control.is_stopped()
    }
    pub fn post_syscall(&mut self) -> Result<(), HostedThreadError> {
        if self.process.halt().is_some() {
            return Err(HostedThreadError::Halted(self.process.clone()));
        }
        self.process.post_syscall(&self.slot.thread);
        if self.process.halt().is_some() {
            return Err(HostedThreadError::Halted(self.process.clone()));
        }
        Ok(())
    }
    pub fn finish(&mut self) -> Result<(), HostedThreadError> {
        if self.finished {
            return Ok(());
        }

        if self.process.halt().is_some() {
            return Err(HostedThreadError::Halted(self.process.clone()));
        }
        self.process.exit_thread_with_context(
            self.slot.identity.id,
            Some(self.slot.identity.clone()),
            self.exit_context(),
        );
        self.post_syscall()?;
        self.finished = true;
        Ok(())
    }
}
impl Process {
    pub fn halt(&self) -> Option<Arc<ProcessHalt>> {
        if self.halt.is_present() {
            self.halt.lock().unwrap().clone()
        } else {
            None
        }
    }
}
#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    impl HostedRetirementCaller {
        pub(crate) fn context(&self) -> crate::RetirementContext {
            self.context.clone()
        }
    }
    use std::time::{Duration, Instant};

    fn wait_call(host: &HostedThread, handles: &[u32], timeout: i64) -> SvcCall {
        let handles_ptr = host.ipc_context().tls_address;
        host.ipc_context()
            .process
            .memory
            .write(
                handles_ptr,
                &handles
                    .iter()
                    .flat_map(|handle| handle.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
        SvcCall::WaitSynchronization {
            handles_ptr,
            handles_count: handles.len() as i32,
            timeout,
        }
    }

    pub(crate) struct FixtureContext<'a> {
        context: *mut jinnxd_cpu::dispatch::lifecycle::ExecutionContext,
        _binding: Option<super::super::current::CurrentBinding>,
        _scheduler: crate::SchedulerGuard<'a>,
    }

    pub(crate) fn thread_context<'a>(
        process: &'a Process,
        thread: &'a Thread,
    ) -> Result<FixtureContext<'a>, KernelError> {
        let scheduler = process.scheduler.lock().unwrap();
        let current = super::super::current::current()
            .is_some_and(|caller| std::ptr::eq(&*caller.slot.thread, thread));
        let stopped = thread.identity.scheduling.is_halted()
            && scheduler.thread(thread.id).is_ok_and(|record| {
                matches!(
                    record.status,
                    crate::ThreadStatus::Initialized | crate::ThreadStatus::Exited
                ) || record.pause != 0
            });
        let completed = thread.identity.scheduling.is_halted()
            && !thread.identity.scheduling.is_owned()
            && matches!(scheduler.thread(thread.id), Err(KernelError::InvalidHandle));
        if !current && !stopped && !completed {
            return Err(KernelError::InvalidState);
        }
        Ok(FixtureContext {
            context: thread.context.as_ptr(),
            _scheduler: scheduler,
            _binding: None,
        })
    }

    pub(crate) fn host_context(host: &HostedThread) -> FixtureContext<'_> {
        let binding =
            super::super::current::CurrentBinding::enter(host.process.clone(), host.slot.clone());
        let mut context = thread_context(&host.process, &host.slot.thread).unwrap();
        context._binding = Some(binding);
        context
    }

    #[expect(
        unsafe_code,
        reason = "the fixture borrows raw architecture storage while retaining the scheduler transaction"
    )]
    impl std::ops::Deref for FixtureContext<'_> {
        type Target = jinnxd_cpu::dispatch::lifecycle::ExecutionContext;
        fn deref(&self) -> &Self::Target {
            // SAFETY: The fixture retains the scheduler transaction and either its
            // current hosted binding or the checked native halt through this borrow.
            unsafe { &*self.context }
        }
    }
    #[expect(
        unsafe_code,
        reason = "the fixture borrows raw architecture storage while retaining the scheduler transaction"
    )]
    impl std::ops::DerefMut for FixtureContext<'_> {
        fn deref_mut(&mut self) -> &mut Self::Target {
            // SAFETY: The fixture's scheduler guard excludes other fixture borrows;
            // native execution is bound to this caller or halted for the guard.
            unsafe { &mut *self.context }
        }
    }

    fn hosted() -> (ProcessExecutionOwner, Arc<Process>, HostedThread) {
        hosted_in(crate::test_support::registry(0x1000000).unwrap())
    }

    fn hosted_manual() -> (ProcessExecutionOwner, Arc<Process>, HostedThread) {
        let registry = crate::test_support::registry(0x1000000).unwrap();
        crate::scheduler::reset_manual_scheduler(&registry.kernel.scheduler);
        hosted_in(registry)
    }

    fn hosted_in(
        registry: crate::ProcessRegistry,
    ) -> (ProcessExecutionOwner, Arc<Process>, HostedThread) {
        hosted_on(registry.kernel.clone(), 0x51, 0)
    }

    fn hosted_on(
        kernel: Arc<crate::KernelRegistry>,
        process_id: u64,
        thread_id: u64,
    ) -> (ProcessExecutionOwner, Arc<Process>, HostedThread) {
        let input = crate::ProcessMemoryInput::hosted_service(
            b"native-service",
            crate::PreparationOptions::default(),
        )
        .unwrap();
        let config = ProcessConfig {
            process_id,
            main_thread_id: thread_id,
            memory_limit: kernel.resource_limit.values(Resource::Memory).limit as u64,
            thread_limit: 800,
            tls_page_limit: u32::MAX,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        };
        let process = Process::new_from_input(
            input,
            config,
            kernel.resource_limit.clone(),
            kernel,
            Arc::new(AtomicU64::new(thread_id + 1)),
            None,
        )
        .unwrap();
        process.start_hosted().unwrap();
        let id = *process.running.lock().unwrap().slots.keys().next().unwrap();
        let owner = process;
        let process = owner.backing();
        let host = HostedThread::attach(process.clone(), id).unwrap();
        (owner, process, host)
    }

    /// Joins a worker that must finish within five seconds.
    fn join_within<T>(worker: std::thread::JoinHandle<T>) -> T {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !worker.is_finished() {
            assert!(Instant::now() < deadline, "worker was not woken");
            std::thread::sleep(Duration::from_millis(1));
        }
        worker.join().unwrap()
    }

    fn wait_until_waiting(process: &Arc<Process>, id: ThreadId) {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let waiting = process.scheduler.lock().unwrap().thread(id).unwrap().status
                == crate::ThreadStatus::Waiting;
            if waiting {
                return;
            }
            assert!(Instant::now() < deadline, "hosted callback did not park");
            std::thread::yield_now();
        }
    }

    #[test]
    fn hosted_thread_creation_waits_for_resources_on_native_stack() {
        let (_owner, process, mut host) = hosted_manual();
        let limit = process.resources.resource_limit.clone();
        limit.set_limit(Resource::Thread, 2).unwrap();
        let retained = limit.reserve(Resource::Thread, 1).unwrap();
        retained.release_available();
        let id = host.slot.identity.id;
        let stack = crate::runtime::tests::host_context(&host)
            .state
            .registers
            .sp;
        let (completed, result) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            let native = std::thread::current().id();
            let reply = host
                .call(SvcCall::CreateThread {
                    entrypoint: 0x8000000,
                    args_ptr: 0,
                    stack_top: stack,
                    priority: 44,
                    cpu_core: 3,
                })
                .unwrap();
            assert_eq!(std::thread::current().id(), native);
            completed.send(reply).unwrap();
            host
        });
        wait_until_waiting(&process, id);
        assert!(matches!(
            result.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        assert_eq!(limit.values(Resource::Thread).current, 2);
        retained.release();
        let reply = result.recv_timeout(Duration::from_secs(2)).unwrap();
        let mut host = join_within(worker);
        let _callback = host.enter_callback();
        assert_eq!(reply.result, 0);
        assert_ne!(reply.outputs[0], 0);
        assert_eq!(limit.values(Resource::Thread).current, 2);
        host.call(SvcCall::CloseHandle {
            handle: reply.outputs[0] as i32,
        })
        .unwrap();
        host.finish().unwrap();
    }

    #[test]
    fn hosted_pause_waits_for_a_real_child_native_halt() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let caps = [7 | (63 << 4) | (3 << 24)];
        let owner = crate::test_support::process(
            super::super::tests::prepared_instructions(7, 0x1001, 44, 2, &caps, &[0x14000000]),
            ProcessConfig {
                thread_limit: 2,
                ..super::super::tests::config()
            },
        )
        .unwrap();
        owner.start_hosted().unwrap();
        let process = owner.backing();
        let mut host = HostedThread::attach(process.clone(), owner.main_thread_id()).unwrap();
        let callback = host.enter_callback();
        let stack = crate::runtime::tests::host_context(&host)
            .state
            .registers
            .sp;
        let created = host
            .call(SvcCall::CreateThread {
                entrypoint: process.memory().unwrap().entrypoint(),
                args_ptr: 0,
                stack_top: stack,
                priority: 44,
                cpu_core: 3,
            })
            .unwrap();
        assert_eq!(created.result, 0);
        let child = created.outputs[0] as u32;
        let slot = process
            .handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(child)
            .unwrap();
        assert_eq!(
            host.call(SvcCall::StartThread {
                handle: child as i32
            })
            .unwrap()
            .result,
            0
        );
        let deadline = Instant::now() + Duration::from_secs(5);
        while slot.identity.scheduling.is_halted() {
            assert!(Instant::now() < deadline, "native child did not run");
            std::thread::yield_now();
        }
        drop(callback);
        let worker = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            let reply = host.call(SvcCall::SetThreadActivity {
                handle: child as i32,
                pause: true,
            });
            (host, reply)
        });
        let (mut host, reply) = join_within(worker);
        let _callback = host.enter_callback();
        assert_eq!(reply.unwrap().result, 0);
        assert!(slot.identity.scheduling.is_halted());
        assert!(!slot.identity.scheduling.is_owned());
        assert!(!slot.identity.exited().is_signaled());
        host.finish().unwrap();
        drop(_callback);
        owner.shutdown().unwrap();
    }

    #[test]
    fn a_signal_wakes_only_the_hosted_thread_that_waits_on_it() {
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let mut start = |name: &[u8]| {
            let input = crate::ProcessMemoryInput::hosted_service(
                name,
                crate::PreparationOptions::default(),
            )
            .unwrap();
            let process = registry.create_hosted(input).unwrap();
            process.start_hosted().unwrap();
            let id = process.main_thread_id();
            let host = HostedThread::attach(process.clone(), id).unwrap();
            let (readable, writable) = crate::event_pair(process.scheduler.wake());
            let handle = process
                .handles
                .lock()
                .unwrap()
                .insert(Arc::new(readable))
                .unwrap();
            let waiting = process.clone();
            let worker = std::thread::spawn(move || {
                let mut host = host;
                let _callback = host.enter_callback();
                let wait = wait_call(&host, &[handle], -1);
                let reply = host.call(wait);
                (host, reply)
            });
            wait_until_waiting(&waiting, id);
            (process, writable, worker)
        };
        let (_first, first_event, first_worker) = start(b"first");
        let (_second, second_event, second_worker) = start(b"second");
        second_event.signal();
        let (mut second_host, reply) = join_within(second_worker);
        assert_eq!(reply.unwrap().result, 0);
        {
            let _callback = second_host.enter_callback();
            second_host.finish().unwrap();
        }
        assert!(!first_worker.is_finished());
        first_event.signal();
        let (mut first_host, reply) = join_within(first_worker);
        assert_eq!(reply.unwrap().result, 0);
        {
            let _callback = first_host.enter_callback();
            first_host.finish().unwrap();
        }
    }

    #[test]
    fn hosted_foreign_thread_close_waits_for_its_owner_termination() {
        nested_thread_retirement(false);
    }

    #[test]
    fn hosted_callback_release_waits_for_its_owner_termination() {
        nested_thread_retirement(true);
    }

    fn nested_thread_retirement(callback_release: bool) {
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let mut hosts = Vec::new();
        for name in [b"owner".as_slice(), b"caller".as_slice()] {
            let input = crate::ProcessMemoryInput::hosted_service(
                name,
                crate::PreparationOptions::default(),
            )
            .unwrap();
            let process = registry.create_hosted(input).unwrap();
            process.start_hosted().unwrap();
            let id = process.main_thread_id();
            let host = HostedThread::attach(process.clone(), id).unwrap();
            hosts.push((process, host));
        }
        let (caller, mut caller_host) = hosts.pop().unwrap();
        let (owner, mut owner_host) = hosts.pop().unwrap();
        let _owner_callback = owner_host.enter_callback();
        let self_handle = {
            owner
                .handles
                .lock()
                .unwrap()
                .insert(owner.identity.clone())
                .unwrap()
        };
        assert_eq!(
            owner_host
                .call(SvcCall::TerminateProcess {
                    handle: self_handle as i32
                })
                .unwrap()
                .result,
            0
        );
        assert_eq!(owner.resources.thread_count(), 0);
        assert!(owner_host.running());
        let stack = crate::runtime::tests::host_context(&owner_host)
            .state
            .registers
            .sp;
        let created = owner_host
            .call(SvcCall::CreateThread {
                entrypoint: 0x8000000,
                args_ptr: 0,
                stack_top: stack,
                priority: 44,
                cpu_core: 3,
            })
            .unwrap();
        assert_eq!(created.result, 0);
        let original = created.outputs[0] as u32;
        let child = owner
            .handles
            .lock()
            .unwrap()
            .get_typed::<ThreadSlot>(original)
            .unwrap();
        let transferred = caller
            .handles
            .lock()
            .unwrap()
            .insert(child.clone())
            .unwrap();
        assert_eq!(
            owner_host
                .call(SvcCall::CloseHandle {
                    handle: original as i32
                })
                .unwrap()
                .result,
            0
        );
        assert_eq!(owner.resources.thread_count(), 1);
        let limit = registry.kernel.resource_limit.clone();
        assert_eq!(limit.values(Resource::Thread).current, 3);
        crate::runtime::tests::host_context(&caller_host)
            .state
            .registers
            .x[0] = 0x1234;
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _guard = caller_host.enter_callback();
            let reply = if callback_release {
                let action = caller_host
                    .process
                    .handles
                    .lock()
                    .unwrap()
                    .remove(transferred)
                    .unwrap();
                current_retirement_caller()
                    .unwrap()
                    .release(action)
                    .and_then(|result| match result {
                        Ok(()) => Ok(0),
                        Err(fault) => Err(ProcessError::from(fault).into()),
                    })
            } else {
                caller_host
                    .call(SvcCall::CloseHandle {
                        handle: transferred as i32,
                    })
                    .map(|reply| reply.result)
            };
            sender.send(reply).unwrap();
            caller_host
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while owner.resources.thread_count() != 0 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        let reached_owner = owner.resources.thread_count() == 0;
        let early = receiver.recv_timeout(Duration::from_millis(30));
        let returned_early = early.is_ok();
        let pending_charge = limit.values(Resource::Thread).current;
        let pending_status = owner.identity.status();
        let handles = caller.handles.clone();
        let (lookup, observed) = std::sync::mpsc::channel();
        let lookup_worker = std::thread::spawn(move || {
            let _table = handles.lock().unwrap();
            lookup.send(()).unwrap();
        });
        let caller_unlocked = observed.recv_timeout(Duration::from_secs(3)).is_ok();

        let finished = owner_host.finish();
        drop(_owner_callback);

        let reply = match early {
            Ok(reply) => reply,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                receiver.recv_timeout(Duration::from_secs(2)).unwrap()
            }
            Err(error) => panic!("hosted close disconnected: {error}"),
        };
        let mut caller_host = join_within(worker);
        assert!(reached_owner, "last child close did not reach its owner");
        assert!(
            !returned_early,
            "Thread release returned before owner termination; callback finish: {finished:?}, cleanup fault: {:?}",
            owner.halt()
        );
        assert!(finished.is_ok(), "callback cleanup failed: {finished:?}");
        join_within(lookup_worker);
        assert!(caller_unlocked, "retirement held the caller handle table");
        assert_eq!(pending_status, ProcessStatus::Exiting);
        assert_eq!(pending_charge, 3);
        assert_eq!(reply.unwrap(), 0);
        assert_eq!(owner.identity.status(), ProcessStatus::Exited);
        assert_eq!(limit.values(Resource::Thread).current, 1);
        assert_eq!(
            crate::runtime::tests::host_context(&caller_host)
                .state
                .registers
                .x[0],
            0x1234
        );
        let _caller_callback = caller_host.enter_callback();
        caller_host.finish().unwrap();
    }

    #[test]
    fn paused_hosted_callback_keeps_result_parked_during_release() {
        let (_process_owner, process, mut host) = hosted();
        let callback = host.enter_callback();
        let stack = crate::runtime::tests::host_context(&host)
            .state
            .registers
            .sp;
        let created = host
            .call(SvcCall::CreateThread {
                entrypoint: 0x8000000,
                args_ptr: 0,
                stack_top: stack,
                priority: 44,
                cpu_core: 3,
            })
            .unwrap();
        assert_eq!(created.result, 0);
        let (child, action, resources) = {
            let owner = &process;
            let mut handles = owner.handles.lock().unwrap();
            let handle = created.outputs[0] as u32;
            let child = handles.get_typed::<ThreadSlot>(handle).unwrap();
            let action = handles.remove(handle).unwrap();
            (child, action, owner.resources.clone())
        };
        let id = host.slot.identity.id;
        let tls_guard = resources.tls.lock().unwrap();
        let (sender, receiver) = std::sync::mpsc::channel();
        drop(callback);
        let worker = std::thread::spawn(move || {
            let _guard = host.enter_callback();
            let result = current_retirement_caller().unwrap().release(action);
            sender.send(result).unwrap();
            host
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while crate::CountedObject::references(child.as_ref()).count() != 0
            && Instant::now() < deadline
        {
            std::thread::yield_now();
        }
        let entered_release = crate::CountedObject::references(child.as_ref()).count() == 0;
        // The last kernel release is blocked at real TLS destruction, while
        // independent handle lookup remains available to the controller.
        let handles = process.handles.clone();
        let (lookup, observed) = std::sync::mpsc::channel();
        let lookup_worker = std::thread::spawn(move || {
            let _table = handles.lock().unwrap();
            lookup.send(()).unwrap();
        });
        let actor_unlocked = observed.recv_timeout(Duration::from_secs(3)).is_ok();
        process
            .scheduler
            .lock()
            .unwrap()
            .set_activity(id, true)
            .unwrap();
        drop(tls_guard);
        let early = receiver.recv_timeout(Duration::from_millis(30));
        let returned_early = early.is_ok();
        process
            .scheduler
            .lock()
            .unwrap()
            .set_activity(id, false)
            .unwrap();
        let result = early.or_else(|_| receiver.recv_timeout(Duration::from_secs(2)));
        let mut host = join_within(worker);
        let _callback = host.enter_callback();
        let released_charge = resources.resource_limit.values(Resource::Thread).current == 1;
        let finished = host.finish();
        assert!(
            entered_release,
            "the caller did not release the last reference"
        );
        join_within(lookup_worker);
        assert!(actor_unlocked, "the destruction body held the handle table");
        assert!(released_charge, "the kernel release did not finish");
        assert!(!returned_early, "the paused callback consumed its result");
        assert!(matches!(result, Ok(Ok(Ok(())))));
        assert!(finished.is_ok(), "callback cleanup failed: {finished:?}");
    }

    #[test]
    fn hosted_nonzero_release_keeps_the_session_open() {
        use crate::CountedObject;
        let (_process_owner, process, mut host) = hosted();
        let (peer, client) = crate::ipc::session_pair(process.scheduler.wake(), None);
        let extra = crate::KernelReference::retain(client.clone());
        {
            let _guard = host.enter_callback();
            let result = current_retirement_caller()
                .unwrap()
                .release(extra.into_owned());
            assert!(matches!(result, Ok(Ok(()))));
            assert_eq!(client.references().count(), 1);
            assert!(!peer.readiness().is_signaled());
            for action in [
                crate::KernelReference::initial(client).into_owned(),
                crate::KernelReference::initial(peer).into_owned(),
            ] {
                assert!(matches!(
                    current_retirement_caller().unwrap().release(action),
                    Ok(Ok(()))
                ));
            }
        }
        let _callback = host.enter_callback();
        host.finish().unwrap();
    }

    #[test]
    fn callback_own_handle_close_completes_nested_termination() {
        let (_process_owner, process, mut host) = hosted();
        let _callback = host.enter_callback();
        let slot = host.slot.clone();
        let handle = crate::runtime::tests::host_context(&host).state.registers.x[1] as i32;
        assert_eq!(
            host.call(SvcCall::CloseHandle { handle }).unwrap().result,
            0
        );
        assert_eq!(crate::CountedObject::references(slot.as_ref()).count(), 1);
        let limit = slot.identity.resources.resource_limit.clone();
        let hint = limit.values(Resource::Thread).available_current;
        assert_eq!(limit.values(Resource::Thread).current, 1);
        host.finish().unwrap();
        assert_eq!(process.identity.status(), ProcessStatus::Exited);
        assert_eq!(slot.identity.resources.thread_count(), 0);
        assert_eq!(crate::CountedObject::references(slot.as_ref()).count(), 0);
        assert_eq!(limit.values(Resource::Thread).current, 0);
        assert_eq!(limit.values(Resource::Thread).available_current, hint - 2);
    }

    #[test]
    fn callback_tail_releases_hint_twice_and_running_ref_once() {
        let (_process_owner, process, mut host) = hosted();
        let _callback = host.enter_callback();
        let slot = host.slot.clone();
        let limit = slot.identity.resources.resource_limit.clone();
        let before = limit.values(Resource::Thread);
        host.finish().unwrap();
        let after = limit.values(Resource::Thread);
        assert_eq!(after.current, before.current);
        assert_eq!(after.available_current, before.available_current - 2);
        assert_eq!(crate::CountedObject::references(slot.as_ref()).count(), 1);
        assert!(!host.running());
        assert!(process.running.lock().unwrap().slots.is_empty());
        host.finish().unwrap();
        assert_eq!(
            limit.values(Resource::Thread).available_current,
            after.available_current
        );
    }

    #[test]
    fn hosted_explicit_exit_returns_before_the_custom_callback_tail() {
        let (_process_owner, _process, mut host) = hosted();
        let _callback = host.enter_callback();
        let slot = host.slot.clone();
        let limit = slot.identity.resources.resource_limit.clone();
        let before = limit.values(Resource::Thread).available_current;
        assert_eq!(host.call(SvcCall::ExitThread {}).unwrap().result, 0);
        assert!(!host.running());
        assert_eq!(limit.values(Resource::Thread).available_current, before - 1);
        host.finish().unwrap();
        assert_eq!(limit.values(Resource::Thread).available_current, before - 3);
        assert_eq!(crate::CountedObject::references(slot.as_ref()).count(), 1);
    }

    #[test]
    fn hosted_exit_process_returns_before_the_native_post_boundary() {
        let (_process_owner, process, mut host) = hosted();
        let _callback = host.enter_callback();
        let slot = host.slot.clone();
        let limit = slot.identity.resources.resource_limit.clone();
        let before = limit.values(Resource::Thread).available_current;
        assert_eq!(host.call(SvcCall::ExitProcess {}).unwrap().result, 0);
        assert_eq!(process.status(), ProcessStatus::Exited);
        assert_eq!(limit.values(Resource::Thread).available_current, before - 1);
        assert!(!host.running());
        host.finish().unwrap();
        assert_eq!(limit.values(Resource::Thread).available_current, before - 3);
        assert_eq!(crate::CountedObject::references(slot.as_ref()).count(), 0);
    }

    #[test]
    fn hosted_start_never_selects_or_interrupts_an_existing_guest() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        use jinnxd_cpu::guest::SystemRegisterSource;
        struct Progress(AtomicU64);
        #[expect(
            unsafe_code,
            reason = "the test certifies its counter source for generated-code calls"
        )]
        // SAFETY: test counters never change FP controls; a failed assertion
        // aborts at the native boundary instead of unwinding through it.
        unsafe impl jinnxd_cpu::guest::NativeSystemRegisterSource for Progress {}
        impl SystemRegisterSource for Progress {
            fn native_source(&self) -> Option<jinnxd_cpu::guest::NativeSystemRegisters<'_>> {
                Some(jinnxd_cpu::guest::NativeSystemRegisters::new(self))
            }
            fn counter(&self) -> u64 {
                self.0.fetch_add(1, Ordering::AcqRel)
            }
            fn frequency(&self) -> u64 {
                19_200_000
            }
        }
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        crate::scheduler::reset_manual_scheduler(&registry.kernel.scheduler);
        let guest_id = registry
            .create_application(
                super::super::tests::prepared_instructions(
                    7,
                    0x1000,
                    50,
                    3,
                    &[],
                    &[0xd53be040, 0x17ffffff],
                ),
                super::super::tests::config(),
            )
            .unwrap();
        let guest = registry.process(guest_id).unwrap();
        let progress = Arc::new(Progress(AtomicU64::new(0)));
        guest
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
        guest.start().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while progress.0.load(Ordering::Acquire) == 0 {
            assert!(Instant::now() < deadline, "guest did not run");
            std::thread::yield_now();
        }
        let slot = guest.running.lock().unwrap().slots[&guest.main_thread_id()].clone();
        let selected = registry.kernel.scheduler.lock().unwrap().selected(3);
        slot.thread.tls_frame.write(0x100, &[1, 0]).unwrap();
        let before = progress.0.load(Ordering::Acquire);
        let input = crate::ProcessMemoryInput::hosted_service(
            b"host",
            crate::PreparationOptions::default(),
        )
        .unwrap();
        let hosted = registry.create_hosted(input).unwrap();
        hosted.start_hosted().unwrap();
        let mut host = HostedThread::attach(hosted.clone(), hosted.main_thread_id()).unwrap();
        let _callback = host.enter_callback();
        while progress.0.load(Ordering::Acquire) <= before {
            assert!(
                Instant::now() < deadline,
                "hosted startup stopped guest progress"
            );
            std::thread::yield_now();
        }
        let selected_after = registry.kernel.scheduler.lock().unwrap().selected(3);
        let mut flag = [0; 2];
        slot.thread.tls_frame.read(0x102, &mut flag).unwrap();
        host.finish().unwrap();
        let guest_owner = registry.remove(guest_id).unwrap();
        guest_owner.shutdown().unwrap();
        assert_eq!(selected, Some(slot.identity.id));
        assert_eq!(selected_after, selected);
        assert_eq!(
            flag,
            [0, 0],
            "hosted startup interrupted the user-scheduled guest"
        );
        assert!(!hosted.cpu_owner.lock().unwrap().workers_started);
    }

    #[test]
    fn hosted_sleep_uses_timer_and_tls_without_guest_execution() {
        let (_process_owner, process, mut host) = hosted();
        let id = ThreadId(host.ipc_context().thread_id);
        let tls = host.ipc_context().tls_address;
        let expected_tls = crate::runtime::tests::host_context(&host)
            .state
            .registers
            .tpidrro_el0;
        assert_eq!(tls, expected_tls);
        assert_eq!(process.scheduler.lock().unwrap().selected(3), None);
        let worker = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            let reply = host
                .call(SvcCall::SleepThread {
                    timeout: 100_000_000,
                })
                .unwrap();
            assert_eq!(reply.result, 0);
            host.finish().unwrap();
        });
        wait_until_waiting(&process, id);
        // The callback's blocking wait holds neither the process nor scheduler lock.
        join_within(worker);
        let owner = &process;
        assert_eq!(
            owner.scheduler.lock().unwrap().thread(id).unwrap().status,
            crate::ThreadStatus::Exited
        );
        assert_eq!(owner.running.lock().unwrap().slots.len(), 0);
    }

    #[test]
    fn hosted_termination_resumes_same_wait_and_completes_callback() {
        let (_process_owner, process, mut host) = hosted();
        let id = ThreadId(host.ipc_context().thread_id);
        let flag = host.ipc_context().termination_requested.clone();
        let worker = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            let reply = host
                .call(SvcCall::SleepThread { timeout: i64::MAX })
                .unwrap();
            assert_eq!(reply.result, 0);
            host.finish().unwrap();
        });
        wait_until_waiting(&process, id);
        let wake = process.scheduler.lock().unwrap().wake_handle();
        wake.request_termination(id);
        join_within(worker);
        assert!(flag.load(Ordering::Acquire));
        assert_eq!(
            process.scheduler.lock().unwrap().thread(id).unwrap().status,
            crate::ThreadStatus::Exited
        );
    }

    #[test]
    fn hosted_timer_completion_stays_parked_while_force_paused() {
        let (_process_owner, process, mut host) = hosted();
        let id = ThreadId(host.ipc_context().thread_id);
        let (sender, receiver) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            let reply = host
                .call(SvcCall::SleepThread {
                    timeout: 100_000_000,
                })
                .unwrap();
            sender.send(reply).unwrap();
            host.finish().unwrap();
        });
        wait_until_waiting(&process, id);
        process
            .scheduler
            .lock()
            .unwrap()
            .suspend(id, crate::PauseReason::Thread)
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let owner = &process;
            let mut scheduler = owner.scheduler.lock().unwrap();
            scheduler.poll().unwrap();
            if scheduler.thread(id).unwrap().status == crate::ThreadStatus::Runnable {
                break;
            }
            drop(scheduler);
            assert!(Instant::now() < deadline, "timer did not complete");
            std::thread::yield_now();
        }
        assert!(matches!(
            receiver.recv_timeout(Duration::from_millis(30)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        process
            .scheduler
            .lock()
            .unwrap()
            .resume(id, crate::PauseReason::Thread)
            .unwrap();
        assert_eq!(
            receiver
                .recv_timeout(Duration::from_secs(2))
                .unwrap()
                .result,
            0
        );
        join_within(worker);
    }

    #[test]
    fn hosted_sync_request_parks_and_resumes_native_stack_and_tls() {
        use jinnxd_memory::GuestMemory;
        let (_process_owner, process, mut client) = hosted();
        let (_server_process_owner, _server_process, mut server_thread) =
            hosted_on(process.kernel.clone(), 0x52, 100);
        let client_callback = client.enter_callback();
        let pair = client
            .call(SvcCall::CreateSession {
                is_light: false,
                name_ptr: 0,
            })
            .unwrap();
        assert_eq!(pair.result, 0);
        let server_handle = pair.outputs[0] as u32;
        let client_handle = pair.outputs[1] as u32;
        let server = process
            .handles
            .lock()
            .unwrap()
            .get_typed::<crate::ipc::ServerSession>(server_handle)
            .unwrap();
        let id = ThreadId(client.ipc_context().thread_id);
        let tls = client.ipc_context().tls_address;
        let mut request = [0u8; 12];
        request[..4].copy_from_slice(&4u32.to_le_bytes());
        request[4..8].copy_from_slice(&1u32.to_le_bytes());
        request[8..].copy_from_slice(&0x11223344u32.to_le_bytes());
        client
            .ipc_context()
            .process
            .memory
            .write(tls, &request)
            .unwrap();
        crate::runtime::tests::host_context(&client)
            .state
            .registers
            .x[0] = 0x1234;
        drop(client_callback);
        let _server_callback = server_thread.enter_callback();
        let worker = std::thread::spawn(move || {
            let _callback = client.enter_callback();
            let reply = client
                .call(SvcCall::SendSyncRequest {
                    handle: client_handle as i32,
                })
                .unwrap();
            assert_eq!(reply.result, 0);
            assert_eq!(
                crate::runtime::tests::host_context(&client)
                    .state
                    .registers
                    .x[0],
                0x1234
            );
            let mut received = [0u8; 12];
            client
                .ipc_context()
                .process
                .memory
                .read(tls, &mut received)
                .unwrap();
            assert_eq!(&received[8..], &0x55667788u32.to_le_bytes());
            assert_eq!(
                client
                    .call(SvcCall::CloseHandle {
                        handle: client_handle as i32
                    })
                    .unwrap()
                    .result,
                0
            );
            assert_eq!(
                client
                    .call(SvcCall::CloseHandle {
                        handle: server_handle as i32
                    })
                    .unwrap()
                    .result,
                0
            );
            client.finish().unwrap();
        });
        wait_until_waiting(&process, id);
        assert_eq!(process.waiting_threads().len(), 1);
        let context = server_thread.ipc_context();
        let buffer = crate::ipc::CommandBuffer::tls(context.tls_address);
        server.receive(context, buffer).unwrap();
        let mut received = [0u8; 12];
        context
            .process
            .memory
            .read(context.tls_address, &mut received)
            .unwrap();
        assert_eq!(received, request);
        received[..4].fill(0);
        received[8..].copy_from_slice(&0x55667788u32.to_le_bytes());
        context
            .process
            .memory
            .write(context.tls_address, &received)
            .unwrap();
        server.reply(context, buffer).unwrap();
        join_within(worker);
        assert!(process.waiting_threads().is_empty());
        server_thread.finish().unwrap();
    }

    #[test]
    fn hosted_span_reply_receives_tls_and_replies_before_timeout() {
        use jinnxd_memory::GuestMemory;
        let (_client_process_owner, client_process, mut client) = hosted();
        let (_server_process_owner, server_process, mut server) =
            hosted_on(client_process.kernel.clone(), 0x52, 100);
        let client_callback = client.enter_callback();
        let pair = client
            .call(SvcCall::CreateSession {
                is_light: false,
                name_ptr: 0,
            })
            .unwrap();
        let endpoint = client_process
            .handles
            .lock()
            .unwrap()
            .get_typed::<crate::ipc::ServerSession>(pair.outputs[0] as u32)
            .unwrap();
        let server_handle = server_process
            .handles
            .lock()
            .unwrap()
            .insert(endpoint)
            .unwrap();
        drop(client_callback);
        let _server_callback = server.enter_callback();
        let event = server.call(SvcCall::CreateEvent {}).unwrap();
        let mut handles = vec![event.outputs[1] as u32; 64];
        handles.push(server_handle);
        let wait = wait_call(&server, &handles, 0);
        assert_eq!(
            server.call(wait).unwrap().result,
            u64::from(KernelError::MaximumExceeded.result_code())
        );
        let registers = crate::runtime::tests::host_context(&server)
            .state
            .registers
            .x;
        let id = ThreadId(client.ipc_context().thread_id);
        let request = [4u32, 1, 0x11223344].map(u32::to_le_bytes).concat();
        client
            .ipc_context()
            .process
            .memory
            .write(client.ipc_context().tls_address, &request)
            .unwrap();
        let worker = std::thread::spawn(move || {
            let _callback = client.enter_callback();
            assert_eq!(
                client
                    .call(SvcCall::SendSyncRequest {
                        handle: pair.outputs[1] as i32
                    })
                    .unwrap()
                    .result,
                0
            );
            let mut data = [0u8; 12];
            client
                .ipc_context()
                .process
                .memory
                .read(client.ipc_context().tls_address, &mut data)
                .unwrap();
            assert_eq!(&data[8..], &0x55667788u32.to_le_bytes());
            client.finish().unwrap();
        });
        wait_until_waiting(&client_process, id);
        let reply = server.reply_and_receive_handles(&handles, 0, 0).unwrap();
        assert_eq!(reply.result, 0);
        assert_eq!(reply.outputs[0], 64);
        let context = server.ipc_context();
        let mut data = [0u8; 12];
        context
            .process
            .memory
            .read(context.tls_address, &mut data)
            .unwrap();
        assert_eq!(&data[..], &request[..]);
        data[..4].fill(0);
        data[8..].copy_from_slice(&0x55667788u32.to_le_bytes());
        context
            .process
            .memory
            .write(context.tls_address, &data)
            .unwrap();
        let reply = server
            .reply_and_receive_handles(&[], server_handle as i32, 0)
            .unwrap();
        assert_eq!(reply.result, u64::from(KernelError::TimedOut.result_code()));
        assert_eq!(
            crate::runtime::tests::host_context(&server)
                .state
                .registers
                .x,
            registers
        );
        join_within(worker);
        server.finish().unwrap();
    }

    #[test]
    fn callback_fault_keeps_one_typed_owner_without_process_cycle() {
        let (_process_owner, process, mut host) = hosted();
        let _callback = host.enter_callback();
        let weak = Arc::downgrade(&process);
        let fault = host.call(SvcCall::Break { reason: 3 }).unwrap_err();
        let HostedThreadError::Halted(owner) = &fault else {
            panic!("expected typed process halt")
        };
        assert!(matches!(
            owner.halt().as_deref(),
            Some(ProcessHalt::Svc(crate::SvcFault::GuestBreak { reason: 3 }))
        ));
        assert!(matches!(host.finish(), Err(HostedThreadError::Halted(_))));
        drop(_callback);
        drop(host);
        drop(process);
        drop(_process_owner);
        assert!(weak.upgrade().is_some());
        drop(fault);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn scheduler_fault_halts_the_owning_process_not_a_hosted_poller() {
        let _native_fault_slots = crate::test_support::lease_native_fault_slots();
        let (_process_owner, process, mut host) = hosted_manual();
        let guest = crate::test_support::process_in_kernel(
            crate::runtime::tests::prepared_instructions(7, 0x1000, 44, 0, &[], &[0x14000000]),
            ProcessConfig {
                process_id: process.config.process_id + 1,
                main_thread_id: 100,
                ..process.config
            },
            process.kernel.resource_limit.clone(),
            process.kernel.clone(),
            Arc::new(AtomicU64::new(100)),
        )
        .unwrap();
        guest.set_execution_paused(true).unwrap();
        guest.start().unwrap();
        let id = guest.main_thread_id();
        {
            let mut scheduler = guest.scheduler.lock().unwrap();
            let now = scheduler.elapsed_ns();
            scheduler.sleep_timeout(id, -1, &|| now).unwrap();
            scheduler.set_priority(id, -1, None).unwrap();
        }
        host.wake_handle().request_termination(id);
        let worker = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            let result = {
                let caller = current_retirement_caller().unwrap();
                caller.sleep_current(host.ipc_context(), 0)
            };
            let finished = host.finish();
            (result, finished)
        });
        let (result, finished) = join_within(worker);
        crate::runtime::tests::wait_native(&guest);
        result.unwrap();
        finished.unwrap();
        assert!(process.halt().is_none());
        assert!(matches!(
            guest.halt().as_deref(),
            Some(ProcessHalt::Scheduler(
                crate::SchedulerError::PriorityIndex(-1)
            ))
        ));
        assert!(guest.shutdown().is_err());
    }

    #[test]
    fn service_break_uses_current_receiver_and_keeps_svc_cleanup() {
        let (_process_owner, process, host) = hosted();
        let (_other_owner, _, mut other) = hosted_on(process.kernel.clone(), 0x52, 100);
        let caller = host.retirement_caller();
        assert!(matches!(
            caller.break_current(other.ipc_context(), 3),
            Err(HostedThreadError::Kernel(KernelError::InvalidState))
        ));
        assert!(matches!(
            caller.break_current(host.ipc_context(), 3),
            Err(HostedThreadError::Kernel(KernelError::InvalidState))
        ));
        let _guard = host.enter_callback();
        assert!(matches!(
            caller.break_current(other.ipc_context(), 3),
            Err(HostedThreadError::Kernel(KernelError::InvalidState))
        ));
        caller.break_current(host.ipc_context(), 1 << 31).unwrap();
        assert!(process.halt().is_none());
        let fault = caller.break_current(host.ipc_context(), 3).unwrap_err();
        let HostedThreadError::Halted(owner) = fault else {
            panic!("Break must retain the existing typed process fault")
        };
        assert!(Arc::ptr_eq(&owner, &process));
        assert!(matches!(
            owner.halt().as_deref(),
            Some(ProcessHalt::Svc(crate::SvcFault::GuestBreak { reason: 3 }))
        ));
        assert_eq!(owner.status(), ProcessStatus::Exited);
        assert_eq!(owner.handles.lock().unwrap().len(), 0);
        assert_eq!(owner.accounting_snapshot().reserved_memory, 0);
        assert!(other.running());
        drop(_guard);
        let _other_callback = other.enter_callback();
        other.finish().unwrap();
    }

    #[test]
    fn service_sleep_uses_active_receiver() {
        use crate::service_host::{HostedOptions, HostedServer, ServiceStorage};
        let (_process_owner, process, host) = hosted();
        let (_other_process_owner, other_process, mut other) =
            hosted_on(process.kernel.clone(), 0x52, 100);
        let options = || HostedOptions {
            storage: ServiceStorage::Hle { sm_server: false },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        };
        let receiver =
            HostedServer::new(&process, ThreadId(host.ipc_context().thread_id), options()).unwrap();
        let wrong_receiver = HostedServer::new(
            &other_process,
            ThreadId(other.ipc_context().thread_id),
            options(),
        )
        .unwrap();
        assert!(receiver.sleep_current_thread(50_000_000).is_err());
        // The callback runs on a worker so a lost wake fails the test instead of
        // hanging it.
        let worker = std::thread::spawn(move || {
            let _guard = host.enter_callback();
            let rejected = wrong_receiver.sleep_current_thread(50_000_000);
            let Err(jinnxd_ipc::ServiceFault::Native(error)) = rejected else {
                panic!("wrong receiver must reject the active caller");
            };
            assert!(matches!(
                error.downcast_ref::<HostedThreadError>(),
                Some(HostedThreadError::Kernel(KernelError::InvalidState))
            ));
            let started = std::time::Instant::now();
            receiver.sleep_current_thread(50_000_000).unwrap();
            assert!(started.elapsed() >= Duration::from_millis(45));
            receiver.sleep_current_thread(0).unwrap();
            drop(_guard);
            host
        });
        let mut host = join_within(worker);
        let _callback = host.enter_callback();
        assert!(process.halt().is_none());
        assert!(other.running());
        host.finish().unwrap();
        drop(_callback);
        let _other_callback = other.enter_callback();
        other.finish().unwrap();
    }

    #[test]
    fn receiving_span_checks_full_range_without_copying_payload() {
        use crate::service_host::{HostedOptions, HostedServer, ServiceStorage};
        let (_process_owner, process, mut thread) = hosted();
        let _callback = thread.enter_callback();
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })
            .unwrap();
        assert_eq!(heap.result, 0);
        let address = heap.outputs[0];
        let server = HostedServer::new(
            &process,
            ThreadId(thread.ipc_context().thread_id),
            HostedOptions {
                storage: ServiceStorage::Hle { sm_server: false },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .unwrap();
        server.validate_memory_range(address, 0x200000).unwrap();
        assert!(
            matches!(server.validate_memory_range(address + 0x1fffff, 2),
            Err(jinnxd_ipc::ServiceFault::Host(code))
            if code == KernelError::InvalidMemoryState.result_code())
        );
        assert!(server.validate_memory_range(u64::MAX, 1).is_err());
        server.validate_memory_range(u64::MAX, 0).unwrap();
        thread.finish().unwrap();
    }

    #[test]
    fn writable_region_borrows_and_stages_fragmented_writeback() {
        use crate::service_host::{HostedOptions, HostedServer, ServiceStorage};
        use jinnxd_memory::GuestBacking;
        let (_process_owner, process, mut thread) = hosted();
        let _callback = thread.enter_callback();
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })
            .unwrap();
        assert_eq!(heap.result, 0);
        let address = heap.outputs[0];
        let server = HostedServer::new(
            &process,
            ThreadId(thread.ipc_context().thread_id),
            HostedOptions {
                storage: ServiceStorage::Hle { sm_server: false },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .unwrap();
        let owner = thread.ipc_context().process.memory.clone();
        let old = GuestBacking::new(0x4000).unwrap();
        let replacement = GuestBacking::new(0x4000).unwrap();
        old.write(0, &[0x55; 0x4000]).unwrap();
        replacement.write(0, &[0xaa; 0x4000]).unwrap();
        owner
            .lock_mut()
            .memory
            .map_backing(address, old.clone(), 0, 0x2000)
            .unwrap();
        let mut direct = server.acquire_writable_region(address, 0x2000).unwrap();
        assert_eq!(direct.size(), 0x2000);
        owner
            .lock_mut()
            .memory
            .map_backing(address, replacement.clone(), 0, 0x2000)
            .unwrap();
        let mut acquired = [0; 8];
        direct.read(0x1000, &mut acquired).unwrap();
        assert_eq!(acquired, [0x55; 8]);
        assert!(direct.write(0x1fff, &[1, 2]).is_err());
        direct.clear().unwrap();
        drop(direct); // Error return: direct writes have already reached the acquired old storage.
        let mut bytes = [0; 0x2000];
        old.read(0, &mut bytes).unwrap();
        assert!(bytes.iter().all(|b| *b == 0));
        owner.ipc_read(address, &mut bytes).unwrap();
        assert!(bytes.iter().all(|b| *b == 0xaa));

        old.write(0, &[0x55; 0x4000]).unwrap();
        {
            let mut memory = owner.lock_mut();
            memory
                .memory
                .map_backing(address, old.clone(), 0, 0x1000)
                .unwrap();
            memory
                .memory
                .map_backing(address + 0x1000, old.clone(), 0x3000, 0x1000)
                .unwrap();
        }
        let mut abandoned = server.acquire_writable_region(address, 0x2000).unwrap();
        abandoned.clear().unwrap();
        drop(abandoned); // Fragmented error return discards the modified staging bytes.
        owner.ipc_read(address, &mut bytes).unwrap();
        assert!(bytes.iter().all(|b| *b == 0x55));
        let mut staged = server.acquire_writable_region(address, 0x2000).unwrap();
        staged.write(0, &[0x33; 0x2000]).unwrap();
        owner
            .lock_mut()
            .memory
            .map_backing(address, replacement.clone(), 0, 0x2000)
            .unwrap();
        let mut acquired = [0; 8];
        staged.read(0x1000, &mut acquired).unwrap();
        assert_eq!(acquired, [0x33; 8]);
        staged.commit().unwrap(); // Successful disposal resolves the current virtual mapping.
        owner.ipc_read(address, &mut bytes).unwrap();
        assert!(bytes.iter().all(|b| *b == 0x33));
        old.read(0, &mut bytes).unwrap();
        assert!(bytes.iter().all(|b| *b == 0x55));
        {
            let mut memory = owner.lock_mut();
            memory
                .memory
                .map_backing(address, old.clone(), 0, 0x1000)
                .unwrap();
            memory
                .memory
                .map_backing(address + 0x1000, old.clone(), 0x3000, 0x1000)
                .unwrap();
        }
        let mut faulted = server.acquire_writable_region(address, 0x2000).unwrap();
        faulted.write(0, &[7; 8]).unwrap();
        assert!(faulted.write(0x2000, &[1]).is_err());
        owner
            .lock_mut()
            .memory
            .unmap(address + 0x1000, 0x1000)
            .unwrap();
        assert!(
            matches!(faulted.commit(), Err(jinnxd_ipc::ServiceFault::Host(code))
            if code == KernelError::InvalidMemoryState.result_code())
        );
        old.read(0, &mut bytes).unwrap();
        assert_eq!(&bytes[..8], &[7; 8]);
        assert!(bytes[8..].iter().all(|b| *b == 0x55));
        thread.finish().unwrap();
    }

    #[test]
    fn native_file_read_keeps_backing_and_stages_to_current_va() {
        use crate::service_host::{HostedOptions, HostedServer, ServiceStorage};
        use jinnxd_memory::GuestBacking;
        let path = std::env::temp_dir().join(format!("receiving-file-{}", std::process::id()));
        std::fs::write(&path, [0x33; 32]).unwrap();
        for fragmented in [false, true] {
            let (_process_owner, process, mut thread) = hosted();
            let _callback = thread.enter_callback();
            let address = thread
                .call(SvcCall::SetHeapSize { size: 0x200000 })
                .unwrap()
                .outputs[0];
            let server = HostedServer::new(
                &process,
                ThreadId(thread.ipc_context().thread_id),
                HostedOptions {
                    storage: ServiceStorage::Hle { sm_server: false },
                    domain_entries: 0,
                    max_domains: 0,
                    ignore_missing: false,
                },
            )
            .unwrap();
            let owner = thread.ipc_context().process.memory.clone();
            let old = GuestBacking::new(0x4000).unwrap();
            let replacement = GuestBacking::new(0x2000).unwrap();
            old.fill(0, 0x4000, 0x55).unwrap();
            replacement.fill(0, 0x2000, 0xaa).unwrap();
            {
                let mut memory = owner.lock_mut();
                memory
                    .memory
                    .map_backing(address, old.clone(), 0, 0x1000)
                    .unwrap();
                memory
                    .memory
                    .map_backing(
                        address + 0x1000,
                        old.clone(),
                        if fragmented { 0x3000 } else { 0x1000 },
                        0x1000,
                    )
                    .unwrap();
            }
            let mut output = server.acquire_writable_region(address, 0x2000).unwrap();
            assert_eq!(output.owned_bytes().is_some(), fragmented);
            owner
                .lock_mut()
                .memory
                .map_backing(address, replacement.clone(), 0, 0x2000)
                .unwrap();
            let mut file = std::fs::File::open(&path).unwrap();
            assert_eq!(output.read_file(0xff0, 48, &mut file).unwrap(), 32);
            let mut bytes = [0; 48];
            output.read(0xff0, &mut bytes).unwrap();
            assert_eq!(&bytes[..32], &[0x33; 32]);
            assert_eq!(&bytes[32..], &[0x55; 16]);
            replacement.read(0xff0, &mut bytes).unwrap();
            assert_eq!(bytes, [0xaa; 48]);
            old.read(0xff0, &mut bytes).unwrap();
            assert_eq!(&bytes[..16], &[if fragmented { 0x55 } else { 0x33 }; 16]);
            output.commit().unwrap();
            replacement.read(0xff0, &mut bytes).unwrap();
            if fragmented {
                assert_eq!(&bytes[..32], &[0x33; 32]);
                assert_eq!(&bytes[32..], &[0x55; 16]);
            } else {
                assert_eq!(bytes, [0xaa; 48]);
            }
            thread.finish().unwrap();
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn receiving_copy_keeps_overlap_mapping_and_snapshot_bytes() {
        use crate::service_host::{HostedOptions, HostedServer, ServiceStorage};
        use jinnxd_memory::GuestBacking;
        let (_process_owner, process, mut thread) = hosted();
        let _callback = thread.enter_callback();
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })
            .unwrap();
        let address = heap.outputs[0];
        let server = HostedServer::new(
            &process,
            ThreadId(thread.ipc_context().thread_id),
            HostedOptions {
                storage: ServiceStorage::Hle { sm_server: false },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .unwrap();
        let owner = thread.ipc_context().process.memory.clone();
        let old = GuestBacking::new(0x4000).unwrap();
        let replacement = GuestBacking::new(0x4000).unwrap();
        owner
            .lock_mut()
            .memory
            .map_backing(address, old.clone(), 0, 0x2000)
            .unwrap();
        let bytes: Vec<u8> = (0..128).collect();
        old.write(0, &bytes).unwrap();
        let direct = server
            .try_acquire_writable_region(address, bytes.len())
            .unwrap();
        server.write_region(address + 16, &direct).unwrap();
        let mut copied = [0; 128];
        old.read(16, &mut copied).unwrap();
        assert_eq!(copied.as_slice(), bytes);
        old.write(0, &bytes).unwrap();
        owner
            .lock_mut()
            .memory
            .map_backing(address, replacement.clone(), 0, 0x2000)
            .unwrap();
        server.write_region(address, &direct).unwrap();
        replacement.read(0, &mut copied).unwrap();
        assert_eq!(copied.as_slice(), bytes);

        old.write(0, &[0x11; 0x1000]).unwrap();
        old.write(0x1000, &[0x22; 0x1000]).unwrap();
        {
            let mut memory = owner.lock_mut();
            memory
                .memory
                .map_backing(address, old.clone(), 0, 0x2000)
                .unwrap();
            memory
                .memory
                .map_backing(address + 0x4000, old.clone(), 0x1000, 0x1000)
                .unwrap();
            memory
                .memory
                .map_backing(address + 0x5000, old.clone(), 0, 0x1000)
                .unwrap();
        }
        assert!(
            server
                .try_acquire_writable_region(address + 0x4000, 0x2000)
                .is_none()
        );
        let direct = server.try_acquire_writable_region(address, 0x2000).unwrap();
        server.write_region(address + 0x4000, &direct).unwrap();
        let mut pages = [0; 0x2000];
        old.read(0, &mut pages).unwrap();
        assert!(pages[..0x1000].iter().all(|byte| *byte == 0x22));
        assert!(pages[0x1000..].iter().all(|byte| *byte == 0x11));
        let empty = server.try_acquire_writable_region(u64::MAX, 0).unwrap();
        server.write_region(u64::MAX, &empty).unwrap();
        thread.finish().unwrap();
    }

    #[test]
    fn empty_writable_region_skips_translation_and_holes_fail() {
        use crate::service_host::{HostedOptions, HostedServer, ServiceStorage};
        let (_process_owner, process, mut thread) = hosted();
        let _callback = thread.enter_callback();
        let heap = thread
            .call(SvcCall::SetHeapSize { size: 0x200000 })
            .unwrap();
        assert_eq!(heap.result, 0);
        let server = HostedServer::new(
            &process,
            ThreadId(thread.ipc_context().thread_id),
            HostedOptions {
                storage: ServiceStorage::Hle { sm_server: false },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .unwrap();
        let mut empty = server.acquire_writable_region(u64::MAX, 0).unwrap();
        assert_eq!(empty.size(), 0);
        empty.clear().unwrap();
        empty.write(0, &[]).unwrap();
        empty.commit().unwrap();
        assert!(
            matches!(server.acquire_writable_region(heap.outputs[0] + 0x1fffff, 2),
            Err(jinnxd_ipc::ServiceFault::Host(code)) if code == KernelError::InvalidMemoryState.result_code())
        );
        thread.finish().unwrap();
    }

    #[test]
    fn sdk_startup_resolves_actual_svc_event_endpoints_in_receiver() {
        use crate::service_host::{HostedOptions, HostedServer, ServiceStorage};
        let (_process_owner, process, mut thread) = hosted();
        let _callback = thread.enter_callback();
        let server = HostedServer::new(
            &process,
            ThreadId(thread.ipc_context().thread_id),
            HostedOptions {
                storage: ServiceStorage::Hle { sm_server: false },
                domain_entries: 0,
                max_domains: 0,
                ignore_missing: false,
            },
        )
        .unwrap();
        let pair = thread.call(SvcCall::CreateEvent {}).unwrap();
        assert_eq!(pair.result, 0);
        let write = pair.outputs[0] as u32;
        let read = pair.outputs[1] as u32;
        let writable = server.writable_event_from_handle(write).unwrap();
        let readable = server.readable_event_from_handle(read).unwrap();
        assert!(server.writable_event_from_handle(read).is_none());
        assert!(server.readable_event_from_handle(write).is_none());
        writable.signal();
        assert!(readable.is_signaled());
        readable.clear();
        assert!(!readable.is_signaled());
        server.close_handle(write).unwrap();
        server.close_handle(read).unwrap();
        assert!(server.writable_event_from_handle(write).is_none());
        assert!(server.readable_event_from_handle(read).is_none());
        thread.finish().unwrap();
    }

    /// Two hosted service threads ping-pong events through WaitSynchronization; a
    /// third hosted thread waits on an event nobody signals. Each signal must
    /// wake only its peer, and the idle waiter must use no CPU, during the
    /// traffic or afterwards.
    #[test]
    fn hosted_ping_pong_wakes_only_peer_and_idle_waiters_use_no_cpu() {
        use std::sync::{atomic::AtomicU64, mpsc};
        const ROUNDS: u64 = 20_000;
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let mut start = |name: &[u8]| {
            let input = crate::ProcessMemoryInput::hosted_service(
                name,
                crate::PreparationOptions::default(),
            )
            .unwrap();
            let process = registry.create_hosted(input).unwrap();
            process.start_hosted().unwrap();
            let id = process.main_thread_id();
            let host = HostedThread::attach(process.clone(), id).unwrap();
            let (readable, writable) = crate::event_pair(process.scheduler.wake());
            let handle = process
                .handles
                .lock()
                .unwrap()
                .insert(Arc::new(readable.clone()))
                .unwrap();
            (process, id, host, handle, readable, writable)
        };
        let (_first, _, first_host, first_handle, first_event, first_signal) = start(b"pinga");
        let (_second, _, second_host, second_handle, second_event, second_signal) = start(b"pingb");
        let (idle, idle_id, mut idle_host, idle_handle, _, idle_signal) = start(b"idlec");
        let first_count = Arc::new(AtomicU64::new(0));
        let second_count = Arc::new(AtomicU64::new(0));
        // Workers report through channels so every join below has a deadline.
        let (finished, finished_rx) = mpsc::channel();
        let player = |mut host: HostedThread,
                      handle: u32,
                      event: crate::ReadableEvent,
                      peer: crate::WritableEvent,
                      count: Arc<AtomicU64>| {
            let finished = finished.clone();
            std::thread::spawn(move || {
                let _callback = host.enter_callback();
                let wait = wait_call(&host, &[handle], -1);
                for _ in 0..ROUNDS {
                    assert_eq!(host.call(wait).unwrap().result, 0);
                    event.clear();
                    count.fetch_add(1, Ordering::AcqRel);
                    peer.signal();
                }
                let _ = finished.send(host);
            })
        };
        let first_player = player(
            first_host,
            first_handle,
            first_event,
            second_signal.clone(),
            first_count.clone(),
        );
        let second_player = player(
            second_host,
            second_handle,
            second_event,
            first_signal.clone(),
            second_count.clone(),
        );
        let (idle_finished, idle_rx) = mpsc::channel();
        let (idle_tid_tx, idle_tid) = mpsc::channel();
        let idle_player = std::thread::spawn(move || {
            let _callback = idle_host.enter_callback();
            let _ = idle_tid_tx.send(current_tid());
            let wait = wait_call(&idle_host, &[idle_handle], -1);
            assert_eq!(idle_host.call(wait).unwrap().result, 0);
            let _ = idle_finished.send(idle_host);
        });
        let idle_tid = idle_tid.recv_timeout(Duration::from_secs(5)).unwrap();
        wait_until_waiting(&idle, idle_id);
        let idle_before = thread_cpu_ticks(idle_tid);
        first_signal.signal();
        let mut last = (0, 0);
        let mut progress = Instant::now();
        while second_count.load(Ordering::Acquire) < ROUNDS {
            let now = (
                first_count.load(Ordering::Acquire),
                second_count.load(Ordering::Acquire),
            );
            if now != last {
                last = now;
                progress = Instant::now();
            }
            assert!(
                progress.elapsed() < Duration::from_secs(10),
                "lost wakeup: ping-pong stalled at {last:?} of {ROUNDS} rounds"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        for _ in 0..2 {
            let mut host = finished_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let _callback = host.enter_callback();
            host.finish().unwrap();
        }
        join_within(first_player);
        join_within(second_player);
        let traffic_ticks = thread_cpu_ticks(idle_tid).saturating_sub(idle_before);
        let idle_before = thread_cpu_ticks(idle_tid);
        std::thread::sleep(Duration::from_secs(2));
        let busy = thread_cpu_ticks(idle_tid).saturating_sub(idle_before);
        idle_signal.signal();
        let mut idle_host = idle_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        let _callback = idle_host.enter_callback();
        join_within(idle_player);
        idle_host.finish().unwrap();
        assert!(
            traffic_ticks <= 2,
            "unrelated traffic woke idle hosted thread ({traffic_ticks} ticks)"
        );
        assert!(busy <= 1, "the idle hosted thread used {busy} ticks in 2 s");
    }

    /// The calling thread's kernel id, or 0 where /proc is unavailable.
    fn current_tid() -> u64 {
        std::fs::read_link("/proc/thread-self")
            .ok()
            .and_then(|link| link.file_name()?.to_str()?.parse().ok())
            .unwrap_or(0)
    }

    /// User plus system clock ticks of one thread, or 0 where /proc is
    /// unavailable.
    fn thread_cpu_ticks(tid: u64) -> u64 {
        let Ok(stat) = std::fs::read_to_string(format!("/proc/self/task/{tid}/stat")) else {
            return 0;
        };
        // utime and stime are stat fields 14 and 15: 12 and 13 after ") ".
        let fields: Vec<_> = stat[stat.rfind(')').unwrap() + 2..]
            .split_whitespace()
            .collect();
        fields[11].parse::<u64>().unwrap() + fields[12].parse::<u64>().unwrap()
    }
}
