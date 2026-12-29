//! The bodies of a session's threads, `GPU.MainThread`, `GPU.Back` and
//! `MainLoop`. Each runs its work as stages (`run_stage`), tells the
//! teardown owner what happened and waits for the owner's word, or the
//! front's, before its last stage.
use super::{
    DisplayFrameSource, GpuBack, GpuFront, GuestControl, GuestLifecycle, Result, Waker,
    display_error,
    failure::{SessionFailure, SessionThread, ThreadStage, run_stage},
    host_error,
};
use jinnxd_common::statistics::{FifoThread, PerformanceStatistics};
use std::{
    convert::Infallible,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, RecvTimeoutError, Sender, SyncSender},
    },
    thread,
    time::Duration,
};

/// Maximum wait for GPU commands, or for the guest's load, before checking
/// the stop flag again.
const WAIT_FOR_COMMANDS: Duration = Duration::from_millis(8);
/// The time between session updates. They carry what a person or a debugger
/// asked for and notice that the game ended, none of which needs a core woken
/// more often.
const UPDATE_PERIOD: Duration = Duration::from_millis(10);

/// What a session thread tells the teardown owner.
pub(super) enum Report {
    /// The game ended the session itself.
    Ended,
    Failed(SessionFailure),
    /// `GPU.MainThread` has left its loop: it dispatches nothing more.
    FrontStopped,
    /// `GPU.MainThread` has left its loop and `GPU.Back` has applied its
    /// last record: the GPU dispatches nothing more.
    GpuIdle,
    /// `MainLoop`'s shutdown of the runtime session has ended, with its
    /// failure if it failed.
    SessionShutDown(std::result::Result<(), SessionFailure>),
    /// `MainLoop`'s drop of the session has ended; this gives its guest
    /// memory back.
    SessionDropped(jinnxd_kernel::GuestMemoryRelease),
}

/// A thread's way to the teardown owner, which it wakes with each report.
pub(super) struct Reporter {
    pub reports: Sender<Report>,
    pub waker: Waker,
}
impl Reporter {
    fn send(&self, report: Report) {
        // An owner that is gone has given the thread up.
        if self.reports.send(report).is_ok() {
            (self.waker)();
        }
    }
}

/// What `GPU.MainThread` owns.
pub(super) struct FrontWork {
    pub front: GpuFront,
    pub frames: Box<dyn DisplayFrameSource>,
    pub statistics: Arc<PerformanceStatistics>,
    pub control: GuestControl,
}

/// `GPU.MainThread`: decodes the guest's GPU commands until the stop flag
/// and hands their engine work and the frames to present to `GPU.Back`,
/// then retires its front once the owner says the session's processes and
/// the guest's frames are gone.
pub(super) fn gpu_main(
    work: FrontWork,
    stop: &AtomicBool,
    retire: Receiver<()>,
    reporter: Reporter,
) {
    let FrontWork {
        mut front,
        mut frames,
        statistics,
        control,
    } = work;
    let thread = SessionThread::GpuMain;
    let ran = run_stage(thread, ThreadStage::Running, || {
        run(&mut front, frames.as_mut(), &statistics, &control, stop)
    });
    let consistent = !ran.as_ref().is_err_and(SessionFailure::is_panic);
    if let Err(failure) = ran {
        reporter.send(Report::Failed(failure));
    }
    if consistent {
        front.stop();
        reporter.send(Report::FrontStopped);
    } else {
        // Left mid-dispatch by a panic: the back takes the end of the ring
        // as the front's stop.
        front.abandon();
        reporter.send(Report::FrontStopped);
        if retire.recv().is_err() {
            // Given up by the owner: the frames stay with a renderer nobody
            // drains.
            std::mem::forget(frames);
        }
        return;
    }
    if retire.recv().is_err() {
        // Given up by the owner: retiring could touch a renderer nobody
        // drains, so the front and its frames are leaked.
        log::warn!(target: "Gpu", "GPU.MainThread ends without retiring its front");
        front.abandon();
        std::mem::forget(frames);
        return;
    }
    if let Err(failure) = run_stage(thread, ThreadStage::ReleasingGpuResources, move || {
        front.retire();
        Ok::<(), Infallible>(())
    }) {
        reporter.send(Report::Failed(failure));
    }
}

/// `GPU.Back`: waits for the guest's load, applies the front's records until
/// the front stops, reports that the GPU is idle, then retires its back once
/// the front has retired.
pub(super) fn gpu_back(
    mut back: GpuBack,
    statistics: &PerformanceStatistics,
    stop: &AtomicBool,
    loaded: Option<Receiver<bool>>,
    reporter: Reporter,
) {
    let thread = SessionThread::GpuBack;
    let ran = run_stage(thread, ThreadStage::Starting, || {
        back.renderer().bind_gpu_thread();
        Ok::<(), Infallible>(())
    })
    .and_then(|()| {
        if !wait_for_load(loaded, stop) {
            return Ok(());
        }
        run_stage(thread, ThreadStage::Starting, || {
            back.initialize_shader_cache(|| stop.load(Ordering::Acquire));
            Ok::<(), Infallible>(())
        })?;
        run_stage(thread, ThreadStage::Running, || back.run(statistics))
    });
    let consistent = !ran.as_ref().is_err_and(SessionFailure::is_panic);
    if let Err(failure) = ran {
        reporter.send(Report::Failed(failure));
        back.fail();
    }
    back.wait_for_stop();
    reporter.send(Report::GpuIdle);
    if !back.wait_for_retirement() || !consistent {
        // The front ended without retiring, or a panic left the back
        // mid-record: releasing could touch a renderer nobody drains or
        // panic again, so the back is leaked.
        log::warn!(target: "Gpu", "GPU.Back ends without releasing its GPU resources");
        back.abandon();
        return;
    }
    if let Err(failure) = run_stage(thread, ThreadStage::ReleasingGpuResources, move || {
        back.retire()
    }) {
        reporter.send(Report::Failed(failure));
    }
}

/// Whether the guest loaded. Without a lifecycle there is nothing to load;
/// a stop ends the wait.
fn wait_for_load(loaded: Option<Receiver<bool>>, stop: &AtomicBool) -> bool {
    let Some(loaded) = loaded else {
        return true;
    };
    loop {
        match loaded.recv_timeout(WAIT_FOR_COMMANDS) {
            Ok(started) => return started,
            Err(RecvTimeoutError::Timeout) if !stop.load(Ordering::Acquire) => {}
            Err(_) => return false,
        }
    }
}

/// Processes GPU commands and hands queued display frames to the back until
/// stopped.
fn run(
    front: &mut GpuFront,
    frames: &mut dyn DisplayFrameSource,
    statistics: &PerformanceStatistics,
    control: &GuestControl,
    stop: &AtomicBool,
) -> Result<()> {
    while !stop.load(Ordering::Acquire) {
        if front.runtime().wait_for_commands(WAIT_FOR_COMMANDS) {
            statistics.record_fifo_start(FifoThread::Main);
            let processed = front.dispatch_calls().map_err(host_error);
            statistics.record_fifo_end(FifoThread::Main);
            processed?;
        }
        while !stop.load(Ordering::Acquire) && !control.paused() {
            let Some(frame) = frames.acquire().map_err(display_error)? else {
                break;
            };
            front.present(frame).map_err(host_error)?;
        }
    }
    Ok(())
}

/// `MainLoop`: starts the guest, updates it until the stop flag or its own
/// end, shuts the runtime session down once the owner says the GPU thread is
/// idle, and drops it once the owner says the GPU thread has retired.
pub(super) fn main_loop(
    mut lifecycle: Box<dyn GuestLifecycle>,
    stop: &AtomicBool,
    loaded: SyncSender<bool>,
    proceed: Receiver<()>,
    reporter: Reporter,
) {
    let thread = SessionThread::MainLoop;
    let started = run_stage(thread, ThreadStage::Starting, || lifecycle.start());
    // A GPU thread that stopped waiting has nothing left to start.
    let (Ok(()) | Err(_)) = loaded.send(started.is_ok());
    drop(loaded);
    match started.and_then(|()| {
        run_stage(thread, ThreadStage::Running, || {
            update(&mut *lifecycle, stop)
        })
    }) {
        Ok(true) => reporter.send(Report::Ended),
        Ok(false) => {}
        Err(failure) => reporter.send(Report::Failed(failure)),
    }
    if proceed.recv().is_err() {
        // Nothing else stops the guest and its services.
        log::warn!(target: "Application", "MainLoop shuts the session down without its owner");
    }
    // Even after a panic while running, only this shutdown stops the guest,
    // audio and service threads.
    let shutdown = run_stage(thread, ThreadStage::ShuttingDown, || lifecycle.shutdown());
    let panicked = shutdown.as_ref().is_err_and(SessionFailure::is_panic);
    reporter.send(Report::SessionShutDown(shutdown));
    // The GPU thread's retirement may still reach the guest memory the
    // session owns; an owner that is gone cannot say it has ended.
    if panicked || proceed.recv().is_err() {
        log::warn!(target: "Application", "MainLoop ends without dropping the session");
        std::mem::forget(lifecycle);
        return;
    }
    let guest_memory = lifecycle.take_guest_memory_release();
    if let Err(failure) = run_stage(thread, ThreadStage::DroppingSession, move || {
        drop(lifecycle);
        Ok::<(), Infallible>(())
    }) {
        reporter.send(Report::Failed(failure));
    }
    // The shutdown has ended every guest and service thread, so the memory
    // can go even if the drop panicked.
    if let Some(guest_memory) = guest_memory {
        reporter.send(Report::SessionDropped(guest_memory));
    }
}

/// Updates the session until a stop request; `true` when the session ended
/// itself.
fn update(lifecycle: &mut dyn GuestLifecycle, stop: &AtomicBool) -> Result<bool> {
    while !stop.load(Ordering::Acquire) {
        if lifecycle.update()? {
            return Ok(true);
        }
        thread::sleep(UPDATE_PERIOD);
    }
    Ok(false)
}
