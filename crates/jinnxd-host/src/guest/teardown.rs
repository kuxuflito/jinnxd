//! The session's teardown owner. Each type is the session in one stage, and
//! its method runs the stage and returns the next one:
//! `GuestSession::stop` stops the producers, `Draining::drain`,
//! `Joining::join`, then `Dropping::finish`. Every wait has a deadline; a
//! thread that misses it fails the session and is left behind.
use super::{
    GuestControl, GuestRuntime, Result, Waker,
    failure::{SessionFailure, SessionThread, ThreadStage, install_panic_order},
    threads::{FrontWork, Report, Reporter, gpu_back, gpu_main, main_loop},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, Sender},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// `GPU.MainThread` finishes its dispatch pass after the stop flag, and
/// `GPU.Back` applies the records before the front's stop.
const GPU_IDLE: Duration = Duration::from_secs(10);
/// The presenter's GPU work on the guest's frames completes.
const FRAMES_RELEASED: Duration = Duration::from_secs(5);
/// `MainLoop` shuts the runtime session down: guest processes, the CPU
/// cache, services.
const SESSION_SHUTDOWN: Duration = Duration::from_secs(20);
/// `GPU.MainThread` retires its front, and then `GPU.Back` releases its
/// processes' caches and its GAL producer; each has this long. The kernel can
/// take seconds to unmap the gigabytes a game showed the GPU. A session given
/// up here keeps the game's memory until jinnxd closes, so the limit is for
/// threads that hang.
const GPU_RETIRE: Duration = Duration::from_secs(30);
/// `MainLoop` drops the shut-down runtime session.
const SESSION_DROP: Duration = Duration::from_secs(10);
/// How long `run_to_end` parks between steps; reports and GAL work wake it
/// sooner.
const STEP_WAIT: Duration = Duration::from_millis(1);

/// A stage that has not ended yet, or the next stage.
pub(crate) enum Step<Pending, Done> {
    Pending(Pending),
    Done(Done),
}

/// The render loop and presentation a stopping session still needs.
pub(crate) trait GuestWindow {
    /// Runs the render loop once, so the GPU thread's last commands execute.
    fn render(&mut self);
    /// `true` once presentation reads none of the guest's images.
    fn release_frames(&mut self) -> Result<bool>;
}

/// How a running session ended itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ending {
    /// The game exited or asked to stop.
    Exited,
    Failed,
}

/// What a session's teardown leaves.
pub(crate) struct Outcome {
    /// The first failure, if any.
    pub(crate) failure: Option<SessionFailure>,
    /// A thread left behind may still be working: in the driver, on the
    /// renderer, on the guest's memory or as the guest or a service. Nothing
    /// it uses may be freed, so the process ends without its usual cleanup.
    pub(crate) threads_left_running: bool,
    /// Gives the ended session's guest memory back; the caller releases it
    /// once the renderer has completed the guest's commands. None while a
    /// guest or service thread may run.
    pub(crate) guest_memory: Option<jinnxd_kernel::GuestMemoryRelease>,
    /// `GPU.Back` retired its back, which releases the renderer's GAL
    /// producer for a frontend's next game.
    #[cfg(feature = "rmlui")]
    pub(crate) producer_released: bool,
}

/// A session thread and the channel that tells it to go on to its next
/// teardown stage; `GPU.Back` takes its word from the front instead.
struct Worker {
    thread: JoinHandle<()>,
    proceed: Option<Sender<()>>,
}
impl Worker {
    fn proceed(&self) {
        // A thread that ended early has nothing left to do.
        if let Some(proceed) = &self.proceed {
            let (Ok(()) | Err(_)) = proceed.send(());
        }
    }
}

/// What a worker's wait came to.
enum Reaped {
    /// Joined, or there was no thread.
    Ended,
    Running,
    TimedOut,
}

/// The session's threads and what they reported.
struct Threads {
    stop: Arc<AtomicBool>,
    /// Interrupts a parked dispatch when the session requests stop.
    gpu_runtime: jinnxd_gpu::GpuRuntime,
    reports: Receiver<Report>,
    gpu: Option<Worker>,
    back: Option<Worker>,
    main: Option<Worker>,
    control: GuestControl,
    failure: Option<SessionFailure>,
    ended: bool,
    /// `GPU.MainThread` has left its loop.
    front_stopped: bool,
    gpu_idle: bool,
    /// `GPU.MainThread` was told to retire its front.
    gpu_retiring: bool,
    session_shut_down: bool,
    guest_memory: Option<jinnxd_kernel::GuestMemoryRelease>,
    /// `MainLoop` was told to drop the session.
    session_dropping: bool,
    /// `GPU.MainThread` and `GPU.Back` will retire their halves: they run,
    /// were not given up and did not panic.
    gpu_retires: bool,
    /// A `GPU.MainThread` or `GPU.Back` left behind may still be working,
    /// and may still reach the guest memory the session owns.
    gpu_left_running: bool,
    /// A `MainLoop` left behind may still be working on the session.
    main_left_running: bool,
    /// The session's shutdown panicked, so guest and service threads it had
    /// yet to stop may still run on the leaked session.
    guest_left_running: bool,
    /// When the teardown began.
    began: Instant,
}
impl Threads {
    fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.gpu_runtime.stop_host_driver();
        self.gpu_runtime.interrupt();
    }
    fn collect(&mut self) {
        while let Ok(report) = self.reports.try_recv() {
            match report {
                Report::Ended => self.ended = true,
                Report::FrontStopped => self.front_stopped = true,
                Report::GpuIdle => self.gpu_idle = true,
                Report::SessionShutDown(shutdown) => {
                    self.session_shut_down = true;
                    if let Err(failure) = shutdown {
                        self.guest_left_running = failure.is_panic();
                        self.record(failure);
                    }
                }
                Report::SessionDropped(memory) => self.guest_memory = Some(memory),
                Report::Failed(failure) => self.record(failure),
            }
        }
    }
    fn record(&mut self, failure: SessionFailure) {
        let gpu = matches!(
            failure.thread,
            SessionThread::GpuMain | SessionThread::GpuBack
        );
        if gpu && failure.is_panic() {
            self.gpu_retires = false;
        }
        SessionFailure::keep_first(&mut self.failure, failure);
    }
    fn fail(&mut self, failure: SessionFailure) {
        log::error!(target: "Application", "Session failed: {failure}");
        self.record(failure);
    }
    /// Joins the session threads that ended without being told to, which
    /// only a failure outside their stages does; `stage` is where the
    /// session stood. A thread sends its last report before it ends, so the
    /// reports are read again before an ended thread counts as unreported.
    fn reap_unreported(&mut self, stage: ThreadStage) {
        for thread in [SessionThread::GpuMain, SessionThread::GpuBack] {
            let finished = self
                .gpu_worker(thread)
                .as_ref()
                .is_some_and(|gpu| gpu.thread.is_finished());
            if !finished {
                continue;
            }
            self.collect();
            if !self.gpu_idle {
                let gpu = self.gpu_worker(thread).take().expect("an ended GPU thread");
                self.gpu_retires = false;
                self.fail_ended(gpu, thread, stage);
            }
        }
        if self
            .main
            .as_ref()
            .is_some_and(|main| main.thread.is_finished())
        {
            self.collect();
            if !self.session_shut_down {
                let main = self.main.take().expect("an ended MainLoop");
                self.fail_ended(main, SessionThread::MainLoop, stage);
            }
        }
    }
    /// The worker of `GPU.MainThread` or `GPU.Back`.
    fn gpu_worker(&mut self, thread: SessionThread) -> &mut Option<Worker> {
        match thread {
            SessionThread::GpuBack => &mut self.back,
            _ => &mut self.gpu,
        }
    }
    fn fail_ended(&mut self, worker: Worker, thread: SessionThread, stage: ThreadStage) {
        let panic = worker.thread.join().err();
        self.fail(SessionFailure::ended(thread, stage, panic.as_deref()));
    }
    /// Gives `GPU.MainThread` and `GPU.Back` up: the front's closed channel
    /// tells it to end without touching the renderer, and the end of its
    /// ring tells the back. Idle and not told to retire, they only end.
    fn give_up_gpu(&mut self) {
        let quiet = self.gpu_idle && !self.gpu_retiring;
        for worker in [self.gpu.take(), self.back.take()].into_iter().flatten() {
            let name = worker.thread.thread().name().unwrap_or("a GPU thread");
            log::warn!(target: "Application", "Session teardown: leaving {name} behind");
            self.gpu_left_running |= !quiet && !worker.thread.is_finished();
        }
        self.gpu_retires = false;
    }
    /// Gives `MainLoop` up. Done with its shutdown and not told to drop the
    /// session, it only ends and leaks the session.
    fn give_up_main(&mut self) {
        if let Some(main) = self.main.take() {
            log::warn!(target: "Application", "Session teardown: leaving MainLoop behind");
            let quiet = self.session_shut_down && !self.session_dropping;
            self.main_left_running |= !quiet && !main.thread.is_finished();
        }
    }
    fn time_out(&mut self, thread: SessionThread, stage: ThreadStage, limit: Duration) {
        self.fail(SessionFailure::timed_out(thread, stage, limit));
    }
}
impl Drop for Threads {
    /// Never waits: threads still owned are stopped and left to end on their
    /// own.
    fn drop(&mut self) {
        if self.gpu.is_some() || self.back.is_some() || self.main.is_some() {
            self.request_stop();
            log::error!(
                target: "Application",
                "Session teardown: dropped before its end; its threads end on their own"
            );
        }
    }
}

/// Joins `worker` once its thread has ended, or reports that it runs or
/// missed `deadline`.
fn reap(
    worker: &mut Option<Worker>,
    thread: SessionThread,
    stage: ThreadStage,
    deadline: Instant,
    failure: &mut Option<SessionFailure>,
) -> Reaped {
    let Some(running) = worker else {
        return Reaped::Ended;
    };
    if !running.thread.is_finished() {
        return if Instant::now() < deadline {
            Reaped::Running
        } else {
            Reaped::TimedOut
        };
    }
    let ended = worker.take().expect("a running worker").thread.join();
    if let Err(panic) = ended {
        // The thread's stages catch its panics; this one hit outside them.
        SessionFailure::keep_first(failure, SessionFailure::ended(thread, stage, Some(&*panic)));
    }
    Reaped::Ended
}

/// A running session: its `GPU.MainThread`, `GPU.Back` and `MainLoop`.
pub(crate) struct GuestSession {
    threads: Threads,
}
impl GuestSession {
    /// Spawns the session's threads and returns at once; `waker` wakes the
    /// owner when a thread reports. A thread that cannot start fails the
    /// session.
    pub(crate) fn start(runtime: GuestRuntime, waker: Waker) -> Self {
        let GuestRuntime {
            executor,
            frames,
            statistics,
            control,
            lifecycle,
            firmware: _,
        } = runtime;
        install_panic_order();
        control.set_waker(Some(waker.clone()));
        let stop = Arc::new(AtomicBool::new(false));
        let (reports, received) = mpsc::channel();
        let (front, back) = executor.split();
        let mut threads = Threads {
            stop: stop.clone(),
            gpu_runtime: front.runtime().clone(),
            reports: received,
            gpu: None,
            back: None,
            main: None,
            control: control.clone(),
            failure: None,
            ended: false,
            front_stopped: false,
            gpu_idle: false,
            gpu_retiring: false,
            session_shut_down: false,
            guest_memory: None,
            session_dropping: false,
            gpu_retires: false,
            gpu_left_running: false,
            main_left_running: false,
            guest_left_running: false,
            began: Instant::now(),
        };
        let reporter = || Reporter {
            reports: reports.clone(),
            waker: waker.clone(),
        };
        let (loaded, load) = match lifecycle {
            Some(_) => {
                let (loaded, load) = mpsc::sync_channel(1);
                (Some(loaded), Some(load))
            }
            None => (None, None),
        };
        let back_stop = stop.clone();
        let back_reporter = reporter();
        let back_statistics = statistics.clone();
        match thread::Builder::new()
            .name(SessionThread::GpuBack.name().into())
            .spawn(move || gpu_back(back, &back_statistics, &back_stop, load, back_reporter))
        {
            Ok(thread) => {
                threads.back = Some(Worker {
                    thread,
                    proceed: None,
                })
            }
            Err(error) => threads.fail(SessionFailure::error(
                SessionThread::GpuBack,
                ThreadStage::Starting,
                error,
            )),
        }
        let work = FrontWork {
            front,
            frames,
            statistics,
            control,
        };
        let (retire, retired) = mpsc::channel();
        let gpu_stop = stop.clone();
        let gpu_reporter = reporter();
        match thread::Builder::new()
            .name(SessionThread::GpuMain.name().into())
            .spawn(move || gpu_main(work, &gpu_stop, retired, gpu_reporter))
        {
            Ok(thread) => {
                threads.gpu = Some(Worker {
                    thread,
                    proceed: Some(retire),
                });
                threads.gpu_retires = threads.back.is_some();
            }
            Err(error) => threads.fail(SessionFailure::error(
                SessionThread::GpuMain,
                ThreadStage::Starting,
                error,
            )),
        }
        if let (Some(lifecycle), Some(loaded)) = (lifecycle, loaded) {
            let (proceed, told) = mpsc::channel();
            let main_reporter = reporter();
            match thread::Builder::new()
                .name(SessionThread::MainLoop.name().into())
                .spawn(move || main_loop(lifecycle, &stop, loaded, told, main_reporter))
            {
                Ok(thread) => {
                    threads.main = Some(Worker {
                        thread,
                        proceed: Some(proceed),
                    })
                }
                Err(error) => threads.fail(SessionFailure::error(
                    SessionThread::MainLoop,
                    ThreadStage::Starting,
                    error,
                )),
            }
        }
        Self { threads }
    }
    /// How the session ended itself, once it did.
    pub(crate) fn poll(&mut self) -> Option<Ending> {
        self.threads.collect();
        // Before the stop, a session thread waits for its owner at its end.
        self.threads.reap_unreported(ThreadStage::Running);
        if self.threads.failure.is_some() {
            Some(Ending::Failed)
        } else if self.threads.ended {
            Some(Ending::Exited)
        } else {
            None
        }
    }
    /// Stops the producers: the session threads' loops end at their next
    /// pass. The caller has already detached the guest's input and stopped
    /// presenting its frames.
    pub(crate) fn stop(mut self) -> Stopping {
        log::info!(target: "Application", "Session teardown: stopping producers");
        self.threads.request_stop();
        self.threads.began = Instant::now();
        log::info!(target: "Application", "Session teardown: draining");
        Stopping(Stage::Draining(Draining {
            threads: self.threads,
            gpu_deadline: Instant::now() + GPU_IDLE,
            frames_deadline: None,
        }))
    }
}

/// A stopped session whose GPU thread finishes its pass, then whose frames
/// leave the presenter.
struct Draining {
    threads: Threads,
    gpu_deadline: Instant,
    /// Set once the GPU thread is idle or given up.
    frames_deadline: Option<Instant>,
}
impl Draining {
    fn drain(mut self, window: &mut impl GuestWindow) -> Step<Self, Joining> {
        self.threads.collect();
        let frames_deadline = match self.frames_deadline {
            Some(deadline) => deadline,
            None => {
                if !self.gpu_idle() {
                    return Step::Pending(self);
                }
                *self
                    .frames_deadline
                    .insert(Instant::now() + FRAMES_RELEASED)
            }
        };
        if !self.frames_released(window, frames_deadline) {
            return Step::Pending(self);
        }
        Step::Done(Joining::new(self.threads))
    }
    /// `true` once the GPU dispatches nothing more: `GPU.Back` reported that
    /// it is idle, a GPU thread has ended or was given up at the deadline.
    fn gpu_idle(&mut self) -> bool {
        let threads = &mut self.threads;
        threads.reap_unreported(ThreadStage::Running);
        if threads.gpu.is_none() || threads.back.is_none() || threads.gpu_idle {
            return true;
        }
        if Instant::now() < self.gpu_deadline {
            return false;
        }
        // The thread that did not reach its stop: the front, or the back
        // that applies the front's records.
        let late = if threads.front_stopped {
            SessionThread::GpuBack
        } else {
            SessionThread::GpuMain
        };
        threads.time_out(late, ThreadStage::Running, GPU_IDLE);
        threads.give_up_gpu();
        true
    }
    /// `true` once presentation reads none of the guest's images, or gave
    /// them up at the deadline.
    fn frames_released(&mut self, window: &mut impl GuestWindow, deadline: Instant) -> bool {
        let threads = &mut self.threads;
        // A presenter that cannot let the frames go may still read them, so
        // the executor that owns them must not release them.
        let stage = ThreadStage::ReleasingFrames;
        match window.release_frames() {
            Ok(true) => {}
            Ok(false) if Instant::now() < deadline => return false,
            Ok(false) => {
                threads.time_out(SessionThread::Presentation, stage, FRAMES_RELEASED);
                threads.give_up_gpu();
            }
            Err(error) => {
                threads.fail(SessionFailure::error(
                    SessionThread::Presentation,
                    stage,
                    error,
                ));
                threads.give_up_gpu();
            }
        }
        true
    }
}

enum JoinWait {
    ShuttingDown(Instant),
    /// `GPU.MainThread` retires its front.
    Retiring(Instant),
    /// `GPU.Back`, which the front's retirement lets go on, retires its
    /// back.
    RetiringBack(Instant),
}

/// A drained session whose `MainLoop` shuts the runtime session down, then
/// whose `GPU.MainThread` and `GPU.Back` retire and end.
struct Joining {
    threads: Threads,
    wait: JoinWait,
}
impl Joining {
    fn new(threads: Threads) -> Self {
        match &threads.main {
            Some(main) => {
                log::info!(target: "Application", "Session teardown: shutting the session down");
                main.proceed();
                Self {
                    threads,
                    wait: JoinWait::ShuttingDown(Instant::now() + SESSION_SHUTDOWN),
                }
            }
            None => Self::retiring(threads),
        }
    }
    fn retiring(mut threads: Threads) -> Self {
        if let Some(gpu) = &threads.gpu {
            log::info!(target: "Application", "Session teardown: joining GPU.MainThread");
            gpu.proceed();
            threads.gpu_retiring = true;
        }
        Self {
            threads,
            wait: JoinWait::Retiring(Instant::now() + GPU_RETIRE),
        }
    }
    fn join(mut self) -> Step<Self, Dropping> {
        let threads = &mut self.threads;
        threads.collect();
        match self.wait {
            JoinWait::ShuttingDown(deadline) => {
                if !threads.session_shut_down {
                    threads.reap_unreported(ThreadStage::ShuttingDown);
                }
                if !threads.guest_left_running {
                    if threads.session_shut_down || threads.main.is_none() {
                        return Step::Pending(Self::retiring(self.threads));
                    }
                    if Instant::now() < deadline {
                        return Step::Pending(self);
                    }
                    threads.time_out(
                        SessionThread::MainLoop,
                        ThreadStage::ShuttingDown,
                        SESSION_SHUTDOWN,
                    );
                }
                threads.give_up_main();
                // Retiring before the session's shutdown ends could race the
                // services that still use the GPU.
                threads.give_up_gpu();
                Step::Done(Dropping::new(self.threads))
            }
            JoinWait::Retiring(deadline) | JoinWait::RetiringBack(deadline) => {
                let thread = match self.wait {
                    JoinWait::Retiring(_) => SessionThread::GpuMain,
                    _ => SessionThread::GpuBack,
                };
                let stage = ThreadStage::ReleasingGpuResources;
                let worker = match thread {
                    SessionThread::GpuMain => &mut threads.gpu,
                    _ => &mut threads.back,
                };
                match reap(worker, thread, stage, deadline, &mut threads.failure) {
                    Reaped::Running => return Step::Pending(self),
                    Reaped::Ended => {}
                    Reaped::TimedOut => {
                        threads.time_out(thread, stage, GPU_RETIRE);
                        threads.give_up_gpu();
                    }
                }
                if thread == SessionThread::GpuMain && threads.back.is_some() {
                    log::info!(target: "Application", "Session teardown: joining GPU.Back");
                    self.wait = JoinWait::RetiringBack(Instant::now() + GPU_RETIRE);
                    return Step::Pending(self);
                }
                Step::Done(Dropping::new(self.threads))
            }
        }
    }
}

/// A session whose `MainLoop` drops the runtime session and ends.
struct Dropping {
    threads: Threads,
    deadline: Instant,
}
impl Dropping {
    fn new(mut threads: Threads) -> Self {
        if threads.gpu_left_running {
            threads.give_up_main();
        }
        if let Some(main) = &threads.main {
            log::info!(target: "Application", "Session teardown: dropping the session");
            main.proceed();
            threads.session_dropping = true;
        }
        Self {
            threads,
            deadline: Instant::now() + SESSION_DROP,
        }
    }
    /// Joins `MainLoop`, clears the guest's waker and returns the outcome.
    fn finish(mut self) -> Step<Self, Outcome> {
        let threads = &mut self.threads;
        threads.collect();
        let thread = SessionThread::MainLoop;
        let stage = ThreadStage::DroppingSession;
        match reap(
            &mut threads.main,
            thread,
            stage,
            self.deadline,
            &mut threads.failure,
        ) {
            Reaped::Running => return Step::Pending(self),
            Reaped::Ended => {}
            Reaped::TimedOut => {
                threads.time_out(thread, stage, SESSION_DROP);
                threads.give_up_main();
            }
        }
        threads.collect();
        threads.control.set_waker(None);
        let elapsed = threads.began.elapsed().as_millis();
        match &threads.failure {
            None => log::info!(target: "Application", "Session teardown: done in {elapsed} ms"),
            Some(failure) => log::warn!(
                target: "Application",
                "Session teardown: done in {elapsed} ms after a failure: {failure}"
            ),
        }
        Step::Done(Outcome {
            failure: threads.failure.take(),
            threads_left_running: threads.gpu_left_running
                || threads.main_left_running
                || threads.guest_left_running,
            guest_memory: threads.guest_memory.take(),
            #[cfg(feature = "rmlui")]
            producer_released: threads.gpu_retires,
        })
    }
}

/// A session between its stop and its outcome, as a caller holds it.
pub(crate) struct Stopping(Stage);
enum Stage {
    Draining(Draining),
    Joining(Joining),
    Dropping(Dropping),
}
impl Stopping {
    /// Runs the current stage once; the outcome once the last stage ended.
    pub(crate) fn step(self, window: &mut impl GuestWindow) -> Step<Self, Outcome> {
        let next = match self.0 {
            Stage::Draining(draining) => match draining.drain(window) {
                Step::Pending(draining) => Stage::Draining(draining),
                Step::Done(joining) => Stage::Joining(joining),
            },
            Stage::Joining(joining) => match joining.join() {
                Step::Pending(joining) => Stage::Joining(joining),
                Step::Done(dropping) => Stage::Dropping(dropping),
            },
            Stage::Dropping(dropping) => match dropping.finish() {
                Step::Pending(dropping) => Stage::Dropping(dropping),
                Step::Done(outcome) => return Step::Done(outcome),
            },
        };
        Step::Pending(Self(next))
    }
    /// Whether presentation is letting the guest's frames go. A frame
    /// presented meanwhile would read them again.
    #[cfg(feature = "rmlui")]
    pub(crate) fn releasing_frames(&self) -> bool {
        matches!(&self.0, Stage::Draining(draining) if draining.frames_deadline.is_some())
    }
    /// Runs the render loop and the stages until the outcome.
    pub(crate) fn run_to_end(self, window: &mut impl GuestWindow) -> Outcome {
        let mut stage = self;
        loop {
            window.render();
            match stage.step(window) {
                Step::Pending(next) => {
                    stage = next;
                    thread::park_timeout(STEP_WAIT);
                }
                Step::Done(outcome) => return outcome,
            }
        }
    }
}
