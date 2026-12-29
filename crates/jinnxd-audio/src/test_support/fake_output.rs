//! Scripted default output device for native lifecycle tests. Tests drive the
//! opened stream's callbacks and errors through its sink.
use crate::native::{OpenFailure, OpenedOutput, OutputHost, OutputSink};
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

#[derive(Clone)]
pub struct FakeStream {
    pub sink: OutputSink,
    pub channels: u32,
    live: Arc<AtomicBool>,
}
impl FakeStream {
    pub fn live(&self) -> bool {
        self.live.load(Ordering::SeqCst)
    }
}
struct Live(Arc<AtomicBool>);
impl Drop for Live {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct State {
    /// Channel count of the current default device, if any.
    default: Option<u32>,
    streams: Vec<FakeStream>,
    attempts: usize,
}
#[derive(Default)]
pub struct FakeOutput {
    state: Mutex<State>,
    opened: Condvar,
}
impl FakeOutput {
    pub fn new(default: Option<u32>) -> Arc<Self> {
        let host = Arc::new(Self::default());
        host.set_default(default);
        host
    }
    pub fn set_default(&self, channels: Option<u32>) {
        self.state.lock().unwrap().default = channels;
    }
    pub fn attempts(&self) -> usize {
        self.state.lock().unwrap().attempts
    }
    pub fn streams(&self) -> Vec<FakeStream> {
        self.state.lock().unwrap().streams.clone()
    }
    /// Waits until `count` streams have been opened and returns the latest.
    pub fn wait_stream(&self, count: usize, timeout: Duration) -> FakeStream {
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().unwrap();
        while state.streams.len() < count {
            let now = Instant::now();
            assert!(now < deadline, "stream {count} was not opened");
            state = self.opened.wait_timeout(state, deadline - now).unwrap().0;
        }
        state.streams.last().unwrap().clone()
    }
}
impl OutputHost for FakeOutput {
    fn open_default(
        &self,
        _preferred_channels: u32,
        sink: OutputSink,
    ) -> Result<OpenedOutput, OpenFailure> {
        let mut state = self.state.lock().unwrap();
        state.attempts += 1;
        let channels = state.default.ok_or(OpenFailure::NoDevice)?;
        let live = Arc::new(AtomicBool::new(true));
        state.streams.push(FakeStream {
            sink,
            channels,
            live: live.clone(),
        });
        self.opened.notify_all();
        Ok(OpenedOutput {
            channels,
            stream: Box::new(Live(live)),
        })
    }
}
