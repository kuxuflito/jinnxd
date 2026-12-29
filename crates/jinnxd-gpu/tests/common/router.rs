use super::{
    ChannelError, ChannelId, DisplayFrame, GpuBack, GpuFront, GpuRuntime, NativeEngineExecutor,
};
use jinnxd_vulkan::compute::ComputeCompiler;
use std::{
    sync::{Arc, mpsc},
    thread,
    time::{Duration, Instant},
};

/// A guest's GPU as a session runs it: the front on the test's thread and
/// the back on a `GPU.Back` thread of its own, which follows the session's
/// sequence (apply, fail, wait for the stop and the retirement, retire). The
/// threads start at the first dispatch, or at `start_with`; until then
/// `executor` configures the executor.
///
/// Unlike a session's `GPU.Back`, the back thread does not bind the GAL
/// producer: the fixture's producer stays bound to the test's thread, which
/// reads results through it, so the back takes the paths of a thread other
/// than the GPU thread.
pub struct Gpu {
    compiler: Arc<ComputeCompiler>,
    executor: Option<NativeEngineExecutor>,
    front: Option<GpuFront>,
    /// The back thread; it returns whether it retired, and its retirement's
    /// result.
    back: Option<thread::JoinHandle<(bool, Result<(), ChannelError>)>>,
    /// The error that failed the back, sent when it failed.
    failure: Option<mpsc::Receiver<ChannelError>>,
    /// The syncpoint `settle` increments, allocated at its first use.
    fence: Option<u32>,
}

impl Gpu {
    pub fn new(executor: NativeEngineExecutor) -> Self {
        Self {
            compiler: executor.shared_compiler(),
            executor: Some(executor),
            front: None,
            back: None,
            failure: None,
            fence: None,
        }
    }
    /// The executor before the threads start.
    pub fn executor(&mut self) -> &mut NativeEngineExecutor {
        self.executor
            .as_mut()
            .expect("the GPU threads have not started")
    }
    /// Starts the threads; `prepare` runs on the back's thread before it
    /// applies any record.
    pub fn start_with(&mut self, prepare: impl FnOnce(&mut GpuBack) + Send + 'static) {
        let executor = self.executor.take().expect("the GPU threads start once");
        let (front, mut back) = executor.split();
        let (failed, failure) = mpsc::channel();
        let back = thread::Builder::new()
            .name("GPU.Back".into())
            .spawn(move || {
                prepare(&mut back);
                if let Err(error) = back.run(&Default::default()) {
                    back.fail();
                    failed.send(error).unwrap();
                }
                back.wait_for_stop();
                if back.wait_for_retirement() {
                    (true, back.retire())
                } else {
                    back.abandon();
                    (false, Ok(()))
                }
            })
            .unwrap();
        self.front = Some(front);
        self.back = Some(back);
        self.failure = Some(failure);
    }
    fn front(&mut self) -> &mut GpuFront {
        if self.front.is_none() {
            self.start_with(|_| {});
        }
        self.front.as_mut().unwrap()
    }
    pub fn shared_compiler(&self) -> Arc<ComputeCompiler> {
        self.compiler.clone()
    }
    pub fn runtime(&mut self) -> &GpuRuntime {
        self.front().runtime()
    }
    pub fn dispatch_calls(&mut self) -> Result<(), ChannelError> {
        self.front().dispatch_calls()
    }
    pub fn present(&mut self, frame: DisplayFrame) -> Result<(), ChannelError> {
        self.front().present(frame)
    }
    /// Stops and retires both halves, returning the error that failed the
    /// back or the back's retirement's. The back must retire within ten
    /// seconds.
    pub fn retire(mut self) -> Result<(), ChannelError> {
        self.front();
        let mut front = self.front.take().unwrap();
        front.stop();
        front.retire();
        let back = self.back.take().unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !back.is_finished() {
            assert!(Instant::now() < deadline, "the back did not retire");
            thread::yield_now();
        }
        let (retired, released) = back.join().unwrap();
        assert!(retired, "the back took the front's retirement");
        match self.failure.take().unwrap().try_recv() {
            Ok(error) => Err(error),
            Err(_) => released,
        }
    }
}

impl Gpu {
    /// Dispatches until syncpoint `point` reaches `value`, as a guest waits
    /// for a fence: the back applies records on its own thread, so an empty
    /// queue does not mean that they ran.
    pub fn dispatch_until(&mut self, point: u32, value: u32, deadline: Instant) {
        loop {
            self.dispatch_calls().unwrap();
            if self.runtime().syncpoints().value(point).unwrap() >= value {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "syncpoint {point} did not reach {value}"
            );
            thread::yield_now();
        }
    }
    /// Dispatches until the back has applied every command queued on
    /// `channel`, by queueing an increment of a syncpoint of its own and
    /// waiting for it. The increment publishes a strict host sync.
    pub fn settle(&mut self, channel: ChannelId, deadline: Instant) {
        let fence = self.fence;
        let runtime = self.runtime();
        let point = fence.unwrap_or_else(|| runtime.syncpoints().allocate(false).unwrap());
        let value = runtime.syncpoints().value(point).unwrap() + 1;
        runtime
            .enqueue_host_commands(
                channel,
                &[(1 << 29) | (1 << 16) | (0x74 / 4), (point << 8) | 1],
            )
            .unwrap();
        self.fence = Some(point);
        self.dispatch_until(point, value, deadline);
    }
    /// Dispatches until the back fails, which ends the ring for the front,
    /// and returns the back's error, as a session reports a `GPU.Back`
    /// failure. A front error is returned as it is.
    pub fn dispatch_to_failure(&mut self, deadline: Instant) -> ChannelError {
        loop {
            match self.dispatch_calls() {
                Ok(()) => {
                    assert!(Instant::now() < deadline, "the GPU did not fail");
                    thread::yield_now();
                }
                Err(ChannelError::Closed) => break,
                Err(error) => return error,
            }
        }
        let failure = self.failure.as_ref().expect("the back runs");
        failure
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .expect("the back ended the ring after its failure")
    }
}

/// Dispatches until a pass ends with the queue empty; an interrupt ends a
/// pass early.
pub fn dispatch_to_idle(gpu: &mut Gpu, deadline: Instant) {
    loop {
        gpu.dispatch_calls().unwrap();
        if !gpu.runtime().wait_for_commands(std::time::Duration::ZERO) {
            break;
        }
        assert!(Instant::now() < deadline, "dispatch did not reach idle");
    }
}
