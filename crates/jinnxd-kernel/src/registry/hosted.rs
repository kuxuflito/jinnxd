use super::*;
use crate::service_host::{HostedRunError, HostedShutdownError};
use std::{sync::Condvar, thread::JoinHandle};

pub type HostedCallback = JoinHandle<Result<(), HostedRunError>>;
pub type HostedCallbackResult = std::thread::Result<Result<(), HostedRunError>>;
type HostedCallbackAttachError = (KernelError, HostedCallback);

pub(super) enum CallbackState {
    Running(HostedCallback, Arc<CallbackCompletion>),
    Joining(Arc<CallbackCompletion>),
    Complete(Option<HostedCallbackResult>, Arc<CallbackCompletion>),
}
pub(super) struct CallbackCompletion {
    native_thread: std::thread::ThreadId,
    done: Mutex<bool>,
    changed: Condvar,
    returned: Option<Arc<CallbackReturn>>,
    failed: std::sync::atomic::AtomicBool,
}
struct CallbackReturn {
    returned: std::sync::atomic::AtomicBool,
    wake: crate::SchedulerWake,
    process: std::sync::Weak<Process>,
}
struct CallbackReturnGuard {
    state: Arc<CallbackReturn>,
    failed: bool,
}
impl Drop for CallbackReturnGuard {
    fn drop(&mut self) {
        if let Some(process) = self.state.process.upgrade() {
            process.publish_hosted_callback_return(self.failed);
        }
        self.state.returned.store(true, Ordering::Release);
        self.state.wake.host_watchers().notify();
    }
}
impl CallbackState {
    fn completion(&self) -> &Arc<CallbackCompletion> {
        match self {
            Self::Running(_, completion)
            | Self::Joining(completion)
            | Self::Complete(_, completion) => completion,
        }
    }
}

/// Join the single callback owner outside registry and process guards. Concurrent
/// disposals wait for the same recorded completion; the callback skips self-join.
pub fn join_hosted_callback(
    registry: &Arc<Mutex<ProcessRegistry>>,
    id: u64,
) -> Result<(), KernelError> {
    let (callback, completion) = {
        let mut registry = registry.lock().unwrap();
        let completion = registry
            .hosted_callbacks
            .get(&id)
            .ok_or(KernelError::InvalidHandle)?
            .completion()
            .clone();
        if completion.native_thread == std::thread::current().id() {
            return Ok(());
        }
        (registry.take_hosted_callback(id), completion)
    };
    if let Some(callback) = callback {
        let result = callback.join();
        registry
            .lock()
            .unwrap()
            .record_hosted_callback_result(id, result)
            .expect("the detached callback retains its Joining record");
    } else {
        let mut done = completion.done.lock().unwrap();
        while !*done {
            done = completion.changed.wait(done).unwrap();
        }
    }
    Ok(())
}

/// Publish native callback return without executing the skipped guest Exit tail.
/// The registry remains the sole join and result owner. A process has at most
/// one callback; a later spawn for it returns `InvalidState`.
pub fn spawn_hosted_callback(
    registry: &Arc<Mutex<ProcessRegistry>>,
    id: u64,
    name: String,
    body: impl FnOnce() -> Result<(), HostedRunError> + Send + 'static,
) -> Result<(), ProcessError> {
    let process = {
        let registry = registry.lock().unwrap();
        let process = registry
            .hosted_process(id)
            .ok_or(KernelError::InvalidHandle)?;
        // A process has one callback owner, including while it is being joined.
        if registry.hosted_callbacks.contains_key(&id) {
            return Err(KernelError::InvalidState.into());
        }
        process
    };
    let wake = process.scheduler.wake().clone();
    let returned = Arc::new(CallbackReturn {
        returned: std::sync::atomic::AtomicBool::new(false),
        wake,
        process: Arc::downgrade(&process),
    });
    let callback_return = returned.clone();
    let callback = match spawn_native(name, move || {
        let mut returned = CallbackReturnGuard {
            state: callback_return,
            failed: true,
        };
        let result = body();
        returned.failed = result.is_err();
        result
    }) {
        Ok(callback) => callback,
        Err(error) => {
            // Facades attach only inside the callback body. A failed spawn
            // leaves the thread unattached for termination to exit.
            return Err(ProcessError::Host(error));
        }
    };
    publish_callback(registry, id, callback, returned);
    Ok(())
}

/// Starts a callback's native thread. When creation fails, `run` is dropped
/// without running.
fn spawn_native<T: Send + 'static>(
    name: String,
    run: impl FnOnce() -> T + Send + 'static,
) -> std::io::Result<JoinHandle<T>> {
    #[cfg(any(test, feature = "fault-injection"))]
    let run = {
        crate::fault::callback_spawn(&name)?;
        crate::fault::tracked(run)
    };
    std::thread::Builder::new().name(name).spawn(run)
}

fn publish_callback(
    registry: &Arc<Mutex<ProcessRegistry>>,
    id: u64,
    callback: HostedCallback,
    returned: Arc<CallbackReturn>,
) {
    let wake = returned.wake.clone();
    registry
        .lock()
        .unwrap()
        .attach_callback(id, callback, Some(returned))
        .expect("new published PID has no prior callback owner");
    // The body can return before its owner is published. Wake after attachment
    // so a shutdown observer cannot miss that earlier return notification.
    wake.host_watchers().notify();
}

fn observe_callback_failures(
    registry: &Arc<Mutex<ProcessRegistry>>,
) -> Result<(), HostedShutdownError> {
    let returned: Vec<_> = {
        let registry = registry.lock().unwrap();
        registry
            .hosted_callbacks
            .iter()
            .filter_map(|(&id, _)| registry.hosted_callback_returned(id).then_some(id))
            .collect()
    };
    for id in returned {
        join_hosted_callback(registry, id)?;
        let result = {
            let mut registry = registry.lock().unwrap();
            match registry.hosted_callbacks.get_mut(&id) {
                Some(CallbackState::Complete(result, completion)) => {
                    if result.is_none() && completion.failed.load(Ordering::Acquire) {
                        return Err(HostedShutdownError::CallbackResultTaken { process_id: id });
                    }
                    if result
                        .as_ref()
                        .is_some_and(|result| !matches!(result, Ok(Ok(()))))
                    {
                        result.take()
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        if let Some(result) = result {
            return Err(HostedShutdownError::Callback {
                process_id: id,
                result: Box::new(result),
            });
        }
    }
    Ok(())
}
/// Runtime health checks report failed native service callbacks before teardown.
pub fn check_hosted_callbacks(
    registry: &Arc<Mutex<ProcessRegistry>>,
) -> Result<(), HostedShutdownError> {
    observe_callback_failures(registry)
}

/// A returned body promises publication of its one native callback owner.
/// Observe attachment before joining so an early failure retains its real result.
fn wait_callback_publication(
    registry: &Arc<Mutex<ProcessRegistry>>,
    id: u64,
    wake: &crate::SchedulerWake,
) -> Result<(), KernelError> {
    let parker = Arc::new(crate::wake::Parker::default());
    let _watch = wake.host_watchers().watch(&parker);
    loop {
        let token = parker.token();
        {
            let registry = registry.lock().unwrap();
            if registry.hosted_callbacks.contains_key(&id) {
                return Ok(());
            }
            if !registry.hosted_processes.contains_key(&id) {
                return Err(KernelError::InvalidHandle);
            }
        }
        parker.wait_after(token);
    }
}

/// Horizon's native disposal caller terminates service processes and releases
/// their constructor references before clearing the registry. Work and joins
/// run outside the registry and process guards.
pub fn shutdown_hosted(registry: &Arc<Mutex<ProcessRegistry>>) -> Result<(), HostedShutdownError> {
    if crate::current_retirement_caller().is_some() {
        return Err(KernelError::InvalidState.into());
    }
    let processes: Vec<_> = registry
        .lock()
        .unwrap()
        .hosted_processes
        .iter()
        .map(|(&id, owner)| (id, owner.backing()))
        .collect();
    let mut failure = None;
    let mut terminated = Vec::new();
    for (id, process) in &processes {
        if let Err(error) = observe_callback_failures(registry) {
            failure.get_or_insert(error);
        }
        match process.terminate() {
            Ok(()) | Err(ProcessError::Kernel(_)) => {}
            Err(
                error @ (ProcessError::HostedCallbackFailed { .. }
                | ProcessError::HostedCallbackReturnedWithoutExit { .. }),
            ) => {
                if let Err(error) =
                    wait_callback_publication(registry, *id, process.scheduler.wake())
                {
                    failure.get_or_insert(error.into());
                    continue;
                }
                if let Err(error) = join_hosted_callback(registry, *id) {
                    failure.get_or_insert(error.into());
                    continue;
                }
                let error = observe_callback_failures(registry)
                    .err()
                    .unwrap_or_else(|| error.into());
                failure.get_or_insert(error);
                continue;
            }
            Err(error) => {
                failure.get_or_insert(error.into());
                continue;
            }
        }
        let reference = process.process_reference.lock().unwrap().take();
        if let Some(reference) = reference
            && let Err(error) = reference.release(&crate::RetirementContext::native())
        {
            failure.get_or_insert(ProcessError::from(error).into());
            continue;
        }
        terminated.push(*id);
    }
    // Kernel termination can wake a common server that another callback joins.
    // Complete every termination request before waiting for those native tails.
    for (id, _) in &processes {
        if registry.lock().unwrap().hosted_callbacks.contains_key(id) {
            if let Err(error) = join_hosted_callback(registry, *id) {
                failure.get_or_insert(error.into());
                terminated.retain(|terminated_id| terminated_id != id);
                continue;
            }
            if let Err(error) = observe_callback_failures(registry) {
                failure.get_or_insert(error);
            }
        }
    }
    let detached: Vec<_> = {
        let mut registry = registry.lock().unwrap();
        let mut detached = Vec::new();
        for id in &terminated {
            if let Some(owner) = registry.hosted_processes.remove(id) {
                detached.push(owner);
            }
            registry.kernel.processes.lock().unwrap().remove(id);
        }
        detached
    };
    for owner in &detached {
        if let Err(error) = owner.shutdown() {
            failure.get_or_insert(error.into());
        }
    }
    drop(detached);
    failure.map_or(Ok(()), Err)
}

impl ProcessRegistry {
    /// Publishes the initialized process before starting its callback.
    pub fn create_hosted(
        &mut self,
        input: crate::ProcessMemoryInput,
    ) -> Result<Arc<Process>, ProcessError> {
        let limit = self.kernel.resource_limit.clone();
        let charge = Process::reserve_image(&input, &limit)?;
        let id = self.next_process_id;
        self.next_process_id = self.next_process_id.wrapping_add(1);
        let config = ProcessConfig {
            process_id: id,
            main_thread_id: 0,
            memory_limit: limit.values(Resource::Memory).limit as u64,
            thread_limit: 800,
            tls_page_limit: u32::MAX,
            check_kernel_version: false,
            allow_code_memory_for_jit: false,
        };
        let owner = Process::new_from_input(
            input,
            config,
            limit,
            self.kernel.clone(),
            self.next_thread_id.clone(),
            charge,
        )?;
        let process = owner.backing();
        self.hosted_processes.insert(id, owner);
        Ok(process)
    }

    /// Detaches failed startup before a native callback has acquired the process.
    /// The caller shuts down the returned owner after releasing the registry guard.
    pub fn remove_hosted_without_callback(
        &mut self,
        id: u64,
    ) -> Result<crate::ProcessExecutionOwner, KernelError> {
        if self.hosted_callbacks.contains_key(&id) {
            return Err(KernelError::InvalidState);
        }
        let owner = self
            .hosted_processes
            .remove(&id)
            .ok_or(KernelError::InvalidHandle)?;
        self.kernel.processes.lock().unwrap().remove(&id);
        Ok(owner)
    }

    pub fn hosted_process(&self, id: u64) -> Option<Arc<Process>> {
        self.hosted_processes
            .get(&id)
            .map(crate::ProcessExecutionOwner::backing)
    }

    /// Lets lifecycle fixtures wait before joining without consuming the result.
    #[cfg(feature = "fault-injection")]
    pub fn hosted_callback_has_returned(&self, id: u64) -> bool {
        self.hosted_callback_returned(id)
    }

    pub(crate) fn hosted_callback_returned(&self, id: u64) -> bool {
        self.hosted_callbacks
            .get(&id)
            .is_some_and(|state| match state {
                CallbackState::Running(callback, completion) => {
                    callback.is_finished()
                        || completion
                            .returned
                            .as_ref()
                            .is_some_and(|returned| returned.returned.load(Ordering::Acquire))
                }
                CallbackState::Joining(completion) => completion
                    .returned
                    .as_ref()
                    .is_some_and(|returned| returned.returned.load(Ordering::Acquire)),
                CallbackState::Complete(_, _) => true,
            })
    }

    /// Rejection leaves the supplied join owner with the caller.
    #[cfg(test)]
    fn attach_hosted_callback(
        &mut self,
        id: u64,
        callback: HostedCallback,
    ) -> Result<(), HostedCallbackAttachError> {
        self.attach_callback(id, callback, None)
    }

    fn attach_callback(
        &mut self,
        id: u64,
        callback: HostedCallback,
        returned: Option<Arc<CallbackReturn>>,
    ) -> Result<(), HostedCallbackAttachError> {
        if !self.hosted_processes.contains_key(&id) {
            return Err((KernelError::InvalidHandle, callback));
        }
        if self.hosted_callbacks.contains_key(&id) {
            return Err((KernelError::InvalidState, callback));
        }
        let completion = Arc::new(CallbackCompletion {
            native_thread: callback.thread().id(),
            done: Mutex::new(false),
            changed: Condvar::new(),
            returned,
            failed: std::sync::atomic::AtomicBool::new(false),
        });
        self.hosted_callbacks
            .insert(id, CallbackState::Running(callback, completion));
        Ok(())
    }

    /// The caller drops its registry guard before joining the returned worker.
    fn take_hosted_callback(&mut self, id: u64) -> Option<HostedCallback> {
        let state = self.hosted_callbacks.get_mut(&id)?;
        if !matches!(state, CallbackState::Running(_, _)) {
            return None;
        }
        let completion = state.completion().clone();
        match std::mem::replace(state, CallbackState::Joining(completion)) {
            CallbackState::Running(callback, _) => Some(callback),
            _ => unreachable!(),
        }
    }

    /// The full host fault may retain a Process, so it belongs outside that Process.
    fn record_hosted_callback_result(
        &mut self,
        id: u64,
        result: HostedCallbackResult,
    ) -> Result<(), (KernelError, HostedCallbackResult)> {
        match self.hosted_callbacks.get_mut(&id) {
            Some(state @ CallbackState::Joining(_)) => {
                let completion = state.completion().clone();
                completion
                    .failed
                    .store(!matches!(&result, Ok(Ok(()))), Ordering::Release);
                *state = CallbackState::Complete(Some(result), completion.clone());
                *completion.done.lock().unwrap() = true;
                completion.changed.notify_all();
                Ok(())
            }
            Some(_) => Err((KernelError::InvalidState, result)),
            None => Err((KernelError::InvalidHandle, result)),
        }
    }

    pub fn take_hosted_callback_result(&mut self, id: u64) -> Option<HostedCallbackResult> {
        match self.hosted_callbacks.get_mut(&id)? {
            CallbackState::Complete(result, _) => result.take(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HostedThread, PreparationOptions, ProcessMemoryInput, ProcessStatus};

    fn input() -> ProcessMemoryInput {
        ProcessMemoryInput::hosted_service(b"native-service", PreparationOptions::default())
            .unwrap()
    }

    /// Fields of a Linux thread's procfs `stat` after the command name.
    fn thread_stat(stat: &std::path::Path) -> Option<Vec<String>> {
        let stat = std::fs::read_to_string(stat).ok()?;
        let fields = stat.rsplit_once(')')?.1.split_whitespace();
        Some(fields.map(str::to_owned).collect())
    }

    /// User plus system CPU time of a Linux thread (`stat` fields 14 and 15,
    /// in 100 Hz clock ticks).
    fn thread_cpu(stat: &std::path::Path) -> Option<std::time::Duration> {
        let fields = thread_stat(stat)?;
        let user: u64 = fields.get(11)?.parse().ok()?;
        let system: u64 = fields.get(12)?.parse().ok()?;
        Some(std::time::Duration::from_millis((user + system) * 10))
    }

    /// A teardown running on its own worker thread.
    struct Teardown<T> {
        stat: Option<std::path::PathBuf>,
        finish: std::sync::mpsc::Receiver<(T, Option<std::time::Duration>)>,
    }
    impl<T: Send + 'static> Teardown<T> {
        fn start(teardown: impl FnOnce() -> T + Send + 'static) -> Self {
            let (started, start) = std::sync::mpsc::channel();
            let (finished, finish) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let stat = std::fs::read_link("/proc/thread-self")
                    .ok()
                    .map(|task| std::path::Path::new("/proc").join(task).join("stat"));
                started.send(stat.clone()).unwrap();
                let before = stat.as_deref().and_then(thread_cpu);
                let result = teardown();
                let after = stat.as_deref().and_then(thread_cpu);
                let _ = finished.send((
                    result,
                    after.zip(before).map(|(after, before)| after - before),
                ));
            });
            Self {
                stat: start.recv().unwrap(),
                finish,
            }
        }

        /// Waits until `ready` holds and the worker sleeps in two samples
        /// 10 ms apart (on Linux; elsewhere waits 100 ms after `ready`).
        fn wait_until_parked(&self, ready: impl Fn() -> bool) {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let sleeping = || {
                self.stat
                    .as_deref()
                    .and_then(thread_stat)
                    .is_some_and(|fields| fields.first().is_some_and(|state| state == "S"))
            };
            loop {
                assert!(
                    std::time::Instant::now() < deadline,
                    "teardown did not park"
                );
                if ready() {
                    if self.stat.is_none() {
                        std::thread::sleep(std::time::Duration::from_millis(100));
                        return;
                    }
                    if sleeping() {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        if sleeping() {
                            return;
                        }
                    }
                }
                std::thread::yield_now();
            }
        }

        /// Returns the result and the worker's CPU time (on Linux). A worker
        /// still running after ten seconds fails the test with its CPU use over
        /// the next second, which tells spinning from blocking.
        fn finish(self) -> (T, Option<std::time::Duration>) {
            let limit = std::time::Duration::from_secs(10);
            match self.finish.recv_timeout(limit) {
                Ok(finished) => finished,
                Err(_) => {
                    let before = self.stat.as_deref().and_then(thread_cpu);
                    std::thread::sleep(std::time::Duration::from_secs(1));
                    let used = self
                        .stat
                        .as_deref()
                        .and_then(thread_cpu)
                        .zip(before)
                        .map(|(after, before)| after - before);
                    panic!(
                        "teardown did not return within {limit:?}; CPU used in the next second: {used:?}"
                    );
                }
            }
        }
    }

    fn bounded_teardown<T: Send + 'static>(
        teardown: impl FnOnce() -> T + Send + 'static,
    ) -> (T, Option<std::time::Duration>) {
        Teardown::start(teardown).finish()
    }

    /// A started hosted process and the facade attached to its main thread.
    fn attached() -> (Arc<Mutex<ProcessRegistry>>, Arc<Process>, HostedThread) {
        let registry = Arc::new(Mutex::new(
            crate::test_support::registry(0x1000000).unwrap(),
        ));
        let process = registry.lock().unwrap().create_hosted(input()).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id();
        let host = HostedThread::attach(process.clone(), id).unwrap();
        (registry, process, host)
    }

    #[test]
    fn second_callback_spawn_rejects_and_keeps_running_thread() {
        let (registry, process, mut host) = attached();
        let (release, released) = std::sync::mpsc::channel::<()>();
        spawn_hosted_callback(&registry, 0x51, "first".into(), move || {
            let _caller = host.enter_callback();
            released.recv().unwrap();
            host.finish()?;
            Ok(())
        })
        .unwrap();
        // The second spawn cannot replace the callback that owns this thread.
        let _failure = crate::fault::fail_callback_spawn("second");
        let second = spawn_hosted_callback(&registry, 0x51, "second".into(), || Ok(()));
        assert!(matches!(
            second,
            Err(ProcessError::Kernel(KernelError::InvalidState))
        ));
        let shutdown = registry.clone();
        let teardown = Teardown::start(move || shutdown_hosted(&shutdown));
        teardown.wait_until_parked(|| process.status() == ProcessStatus::Exiting);
        // Termination still waits for the first callback.
        assert_eq!(process.status(), ProcessStatus::Exiting);
        release.send(()).unwrap();
        let (result, _) = teardown.finish();
        result.unwrap();
        assert!(matches!(
            registry.lock().unwrap().take_hosted_callback_result(0x51),
            Some(Ok(Ok(())))
        ));
    }

    #[test]
    fn shutdown_skips_callback_whose_native_thread_never_started() {
        let registry = Arc::new(Mutex::new(
            crate::test_support::registry(0x1000000).unwrap(),
        ));
        let options = || crate::service_host::HostedOptions {
            storage: crate::service_host::ServiceStorage::Hle { sm_server: false },
            domain_entries: 0,
            max_domains: 0,
            ignore_missing: false,
        };
        let common = crate::service_host::start_hle(&registry, b"Common", options(), None).unwrap();
        common.wait_ready().unwrap();
        let common_pid = common.process().unwrap().identity().id;
        // The second service's process and thread start, but its callback's
        // native thread cannot be created.
        let _failure = crate::fault::fail_callback_spawn("Fs");
        let failed = crate::service_host::start_hle(&registry, b"Fs", options(), None);
        assert!(matches!(&failed, Err(ProcessError::Host(error))
            if error.kind() == std::io::ErrorKind::WouldBlock));
        let failed_pid = registry.lock().unwrap().next_process_id - 1;
        assert!(
            registry
                .lock()
                .unwrap()
                .hosted_process(failed_pid)
                .is_some()
        );
        let shutdown = registry.clone();
        let (result, cpu) = bounded_teardown(move || shutdown_hosted(&shutdown));
        result.unwrap();
        assert!(registry.lock().unwrap().hosted_processes.is_empty());
        assert!(matches!(
            registry
                .lock()
                .unwrap()
                .take_hosted_callback_result(common_pid),
            Some(Ok(Ok(())))
        ));
        if let Some(cpu) = cpu {
            assert!(
                cpu < std::time::Duration::from_secs(1),
                "teardown used {cpu:?} of CPU"
            );
        }
    }

    #[test]
    fn termination_exits_started_host_without_attached_callback() {
        let registry = Arc::new(Mutex::new(
            crate::test_support::registry(0x1000000).unwrap(),
        ));
        let process = registry.lock().unwrap().create_hosted(input()).unwrap();
        process.start_hosted().unwrap();
        let shutdown = registry.clone();
        let (result, cpu) = bounded_teardown(move || shutdown_hosted(&shutdown));
        result.unwrap();
        assert_eq!(process.status(), ProcessStatus::Exited);
        assert!(registry.lock().unwrap().hosted_process(0x51).is_none());
        if let Some(cpu) = cpu {
            assert!(
                cpu < std::time::Duration::from_secs(1),
                "teardown used {cpu:?} of CPU"
            );
        }
    }

    #[test]
    fn callback_publication_wakes_shutdown_after_body_panic() {
        let registry = Arc::new(Mutex::new(
            crate::test_support::registry(0x1000000).unwrap(),
        ));
        let process = registry.lock().unwrap().create_hosted(input()).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id().0;
        let host = HostedThread::attach(process.clone(), crate::ThreadId(id)).unwrap();
        let wake = process.scheduler.lock().unwrap().wake_handle();
        let returned = Arc::new(CallbackReturn {
            returned: std::sync::atomic::AtomicBool::new(false),
            wake: wake.clone(),
            process: Arc::downgrade(&process),
        });
        let callback_return = returned.clone();
        let (release, released) = std::sync::mpsc::channel();
        let body_process = process.clone();
        let callback = std::thread::spawn(move || -> Result<(), HostedRunError> {
            let _returned = CallbackReturnGuard {
                state: callback_return,
                failed: true,
            };
            let _caller = host.enter_callback();
            assert!(!body_process.execution_quiescent());
            released.recv().unwrap();
            std::panic::panic_any(123u32);
        });
        let shutdown_registry = registry.clone();
        let (completed, completion) = std::sync::mpsc::channel();
        let shutdown = std::thread::spawn(move || {
            completed.send(shutdown_hosted(&shutdown_registry)).unwrap();
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while process.status() != ProcessStatus::Exiting && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        let terminating = process.status() == ProcessStatus::Exiting;
        release.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !callback.is_finished() && std::time::Instant::now() < deadline {
            std::thread::yield_now();
        }
        let body_finished = callback.is_finished();
        let before_publication = completion.recv_timeout(std::time::Duration::from_millis(20));
        publish_callback(&registry, 0x51, callback, returned);
        let waiting_before_publication = before_publication.is_err();
        let observed = match before_publication {
            Ok(result) => Ok(result),
            Err(_) => completion.recv_timeout(std::time::Duration::from_secs(2)),
        };
        let publication_woke_shutdown = observed.is_ok();
        if observed.is_err() {
            wake.host_watchers().notify();
        }
        let result = observed.unwrap_or_else(|_| {
            completion
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap()
        });
        shutdown.join().unwrap();
        // Reap the published callback even if shutdown returned an early error.
        let joined = join_hosted_callback(&registry, 0x51);
        joined.unwrap();
        assert!(terminating);
        assert!(body_finished);
        assert!(process.execution_quiescent());
        assert!(waiting_before_publication);
        assert!(
            publication_woke_shutdown,
            "callback attachment lost the observer wake"
        );
        let Err(HostedShutdownError::Callback { process_id, result }) = result else {
            panic!("shutdown lost the late-published native panic");
        };
        assert_eq!(process_id, 0x51);
        let Err(payload) = *result else {
            panic!("lost native panic payload")
        };
        assert_eq!(*payload.downcast::<u32>().unwrap(), 123);
        assert!(registry.lock().unwrap().hosted_process(0x51).is_some());
        assert!(process.halt().is_none());
    }

    #[test]
    fn callback_skips_self_join_while_external_caller_joins() {
        let registry = Arc::new(Mutex::new(
            crate::test_support::registry(0x1000000).unwrap(),
        ));
        let process = registry.lock().unwrap().create_hosted(input()).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id().0;
        let mut host = HostedThread::attach(process, crate::ThreadId(id)).unwrap();
        let weak = Arc::downgrade(&registry);
        let (release, enter) = std::sync::mpsc::channel();
        let callback = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            enter.recv().unwrap();
            join_hosted_callback(&weak.upgrade().unwrap(), 0x51)
                .map_err(crate::HostedThreadError::Kernel)?;
            host.finish()?;
            Ok(())
        });
        registry
            .lock()
            .unwrap()
            .attach_hosted_callback(0x51, callback)
            .unwrap();
        let callback = registry.lock().unwrap().take_hosted_callback(0x51).unwrap();
        release.send(()).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !callback.is_finished() {
            assert!(
                std::time::Instant::now() < deadline,
                "callback attempted self-join"
            );
            std::thread::yield_now();
        }
        registry
            .lock()
            .unwrap()
            .record_hosted_callback_result(0x51, callback.join())
            .unwrap();
        assert!(matches!(
            registry.lock().unwrap().take_hosted_callback_result(0x51),
            Some(Ok(Ok(())))
        ));
    }

    #[test]
    fn concurrent_callback_joiners_wait_outside_guards() {
        let registry = Arc::new(Mutex::new(
            crate::test_support::registry(0x1000000).unwrap(),
        ));
        let process = registry.lock().unwrap().create_hosted(input()).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id().0;
        let mut host = HostedThread::attach(process, crate::ThreadId(id)).unwrap();
        let (release, enter) = std::sync::mpsc::channel();
        let callback = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            enter.recv().unwrap();
            host.finish()?;
            Ok(())
        });
        registry
            .lock()
            .unwrap()
            .attach_hosted_callback(0x51, callback)
            .unwrap();
        let (finished, completion) = std::sync::mpsc::channel();
        let first_registry = registry.clone();
        let first_finished = finished.clone();
        let first = std::thread::spawn(move || {
            first_finished
                .send(join_hosted_callback(&first_registry, 0x51))
                .unwrap();
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            if matches!(
                registry.lock().unwrap().hosted_callbacks.get(&0x51),
                Some(CallbackState::Joining(_))
            ) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "first joiner did not detach callback"
            );
            std::thread::yield_now();
        }
        let second_registry = registry.clone();
        let (started, start) = std::sync::mpsc::channel();
        let second = std::thread::spawn(move || {
            started.send(()).unwrap();
            finished
                .send(join_hosted_callback(&second_registry, 0x51))
                .unwrap();
        });
        start.recv().unwrap();
        assert!(
            completion
                .recv_timeout(std::time::Duration::from_millis(20))
                .is_err()
        );
        assert!(registry.lock().unwrap().hosted_process(0x51).is_some());
        release.send(()).unwrap();
        for _ in 0..2 {
            completion
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap()
                .unwrap();
        }
        first.join().unwrap();
        second.join().unwrap();
        assert!(matches!(
            registry.lock().unwrap().take_hosted_callback_result(0x51),
            Some(Ok(Ok(())))
        ));
        assert!(
            registry
                .lock()
                .unwrap()
                .take_hosted_callback_result(0x51)
                .is_none()
        );
    }

    #[test]
    fn hosted_registry_shares_kernel_for_created_and_started_owners() {
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let before = registry
            .kernel
            .memory_pools
            .region_info(2)
            .unwrap()
            .free_pages;
        let first = registry.create_hosted(input()).unwrap();
        let second = registry.create_hosted(input()).unwrap();
        let weak = Arc::downgrade(&first);
        for (process, id) in [(&first, 0x51), (&second, 0x52)] {
            let owner = process;
            assert_eq!(owner.identity.id, id);
            assert_eq!(owner.status(), ProcessStatus::Created);
            assert!(owner.cpu_engine().is_none());
            assert!(Arc::ptr_eq(&owner.kernel, &registry.kernel));
            assert!(Arc::ptr_eq(
                &owner.resources.resource_limit,
                &registry.kernel.resource_limit
            ));
            assert!(Arc::ptr_eq(
                &registry.kernel.process(id).unwrap(),
                &owner.identity
            ));
        }
        assert_eq!(registry.kernel.context_ids.attempts(), 2);
        assert_eq!(
            registry
                .kernel
                .resource_limit
                .values(Resource::Memory)
                .current,
            0x62000
        );
        assert_eq!(
            registry
                .kernel
                .memory_pools
                .region_info(2)
                .unwrap()
                .free_pages,
            before - 2
        );
        drop(first);
        assert!(weak.upgrade().is_some());
        let first = registry.hosted_process(0x51).unwrap();
        first.start_hosted().unwrap();
        second.start_hosted().unwrap();
        assert!(first.cpu_engine().is_none());
        assert!(second.cpu_engine().is_none());
        let first_id = first.main_thread_id().0;
        let second_id = second.main_thread_id().0;
        assert_ne!(first_id, second_id);
        assert_eq!(
            registry
                .kernel
                .resource_limit
                .values(Resource::Thread)
                .current,
            2
        );
        assert_eq!(
            registry
                .kernel
                .resource_limit
                .values(Resource::Memory)
                .current,
            0x64000
        );
        for core in 0..4 {
            assert_eq!(
                registry.kernel.scheduler.lock().unwrap().selected(core),
                None
            );
        }
        let mut host = HostedThread::attach(first.clone(), crate::ThreadId(first_id)).unwrap();
        assert!(Arc::ptr_eq(
            &host
                .ipc_context()
                .process
                .process_object
                .clone()
                .downcast::<ProcessIdentity>()
                .unwrap(),
            &first.identity
        ));
        {
            let _callback = host.enter_callback();
            host.finish().unwrap();
        }
        let mut second_host = HostedThread::attach(second, crate::ThreadId(second_id)).unwrap();
        {
            let _callback = second_host.enter_callback();
            second_host.finish().unwrap();
        }
    }

    #[test]
    fn hosted_admission_precedes_pid_and_manager_error_consumes_pid() {
        let mut registry = crate::test_support::registry(0x60000).unwrap();
        assert!(matches!(
            registry.create_hosted(input()),
            Err(ProcessError::Kernel(KernelError::ResourceLimitExceeded))
        ));
        assert_eq!(registry.next_process_id, 0x51);
        assert_eq!(registry.kernel.context_ids.attempts(), 0);
        registry
            .kernel
            .resource_limit
            .set_limit(Resource::Memory, 0x1000000)
            .unwrap();
        Arc::get_mut(&mut registry.kernel)
            .unwrap()
            .small_memory_blocks = crate::MemoryBlockSlab::new(0);
        assert!(matches!(
            registry.create_hosted(input()),
            Err(ProcessError::Kernel(KernelError::OutOfResource))
        ));
        assert_eq!(registry.next_process_id, 0x52);
        assert_eq!(registry.kernel.context_ids.attempts(), 1);
        assert_eq!(
            registry
                .kernel
                .resource_limit
                .values(Resource::Memory)
                .current,
            0x60000
        );
        assert!(registry.hosted_processes.is_empty());
        Arc::get_mut(&mut registry.kernel)
            .unwrap()
            .small_memory_blocks = crate::MemoryBlockSlab::new(0x2710);
        let process = registry.create_hosted(input()).unwrap();
        assert_eq!(process.identity.id, 0x52);
        assert_eq!(registry.kernel.context_ids.attempts(), 2);
    }

    #[test]
    fn hosted_start_failure_keeps_the_published_created_process() {
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let process = registry.create_hosted(input()).unwrap();
        registry
            .kernel
            .resource_limit
            .set_limit(Resource::Memory, 0x61000)
            .unwrap();
        assert!(matches!(
            process.start_hosted(),
            Err(ProcessError::Kernel(KernelError::ResourceLimitExceeded))
        ));
        assert_eq!(process.status(), ProcessStatus::Created);
        drop(process);
        assert!(registry.hosted_process(0x51).is_some());
        assert!(registry.kernel.process(0x51).is_some());
        assert_eq!(
            registry
                .kernel
                .resource_limit
                .values(Resource::Memory)
                .current,
            0x61000
        );
    }

    #[test]
    fn callback_join_releases_registry_lock_and_keeps_result() {
        let registry = Arc::new(Mutex::new(
            crate::test_support::registry(0x1000000).unwrap(),
        ));
        let process = registry.lock().unwrap().create_hosted(input()).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id().0;
        let mut host = HostedThread::attach(process, crate::ThreadId(id)).unwrap();
        let factory = Arc::downgrade(&registry);
        let callback = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            let registry = factory.upgrade().unwrap();
            assert!(registry.lock().unwrap().hosted_process(0x51).is_some());
            host.finish()?;
            Ok(())
        });
        registry
            .lock()
            .unwrap()
            .attach_hosted_callback(0x51, callback)
            .unwrap();
        let callback = registry.lock().unwrap().take_hosted_callback(0x51).unwrap();
        assert!(
            registry
                .lock()
                .unwrap()
                .take_hosted_callback(0x51)
                .is_none()
        );
        let result = callback.join();
        registry
            .lock()
            .unwrap()
            .record_hosted_callback_result(0x51, result)
            .unwrap();
        assert!(matches!(
            registry.lock().unwrap().take_hosted_callback_result(0x51),
            Some(Ok(Ok(())))
        ));
        let rejected = std::thread::spawn(|| Ok(()));
        let (error, rejected) = registry
            .lock()
            .unwrap()
            .attach_hosted_callback(0x51, rejected)
            .unwrap_err();
        assert_eq!(error, KernelError::InvalidState);
        rejected.join().unwrap().unwrap();
        let weak = Arc::downgrade(&registry);
        drop(registry);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn callback_fault_and_panic_payloads_stay_outside_process() {
        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        let process = registry.create_hosted(input()).unwrap();
        process.start_hosted().unwrap();
        let id = process.main_thread_id().0;
        let mut host = HostedThread::attach(process.clone(), crate::ThreadId(id)).unwrap();
        let weak = Arc::downgrade(&process);
        drop(process);
        let callback = std::thread::spawn(move || {
            let _callback = host.enter_callback();
            host.call(crate::svc::SvcCall::Break { reason: 3 })?;
            host.finish()?;
            Ok(())
        });
        registry.attach_hosted_callback(0x51, callback).unwrap();
        let callback = registry.take_hosted_callback(0x51).unwrap();
        registry
            .record_hosted_callback_result(0x51, callback.join())
            .unwrap();
        let result = registry.take_hosted_callback_result(0x51).unwrap();
        let retained = match result {
            Ok(Err(HostedRunError::Thread(crate::HostedThreadError::Halted(process)))) => process,
            _ => panic!("lost hosted fault payload"),
        };
        drop(registry);
        assert!(weak.upgrade().is_some());
        drop(retained);
        assert!(weak.upgrade().is_none());

        let mut registry = crate::test_support::registry(0x1000000).unwrap();
        registry.create_hosted(input()).unwrap();
        registry
            .attach_hosted_callback(0x51, std::thread::spawn(|| std::panic::panic_any(123u32)))
            .unwrap();
        let callback = registry.take_hosted_callback(0x51).unwrap();
        registry
            .record_hosted_callback_result(0x51, callback.join())
            .unwrap();
        let Err(payload) = registry.take_hosted_callback_result(0x51).unwrap() else {
            panic!("lost native panic")
        };
        assert_eq!(*payload.downcast::<u32>().unwrap(), 123);
    }
}
