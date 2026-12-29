//! The compositor clock owns guest VSync, independently of WSI retries.
use jinnxd_common::{
    precise_sleep::{TimePointEvent, spin_wait_until_time_point},
    thread_priority,
};
use std::{
    sync::{Arc, Condvar, Mutex, Weak},
    thread::JoinHandle,
    time::{Duration, Instant},
};
/// Below this, the rest of a frame is spun rather than slept.
const SPIN_THRESHOLD: Duration = Duration::from_millis(2);

/// Sleeps precisely to `frame_end`, then spins a short remainder or waits
/// out a long one in whole milliseconds.
fn sleep_until_frame(sleep: &TimePointEvent, frame_end: Instant) {
    if frame_end <= Instant::now() {
        return;
    }
    sleep.sleep_until_time_point(frame_end);
    let remaining = frame_end.saturating_duration_since(Instant::now());
    if remaining < SPIN_THRESHOLD {
        spin_wait_until_time_point(frame_end);
    } else {
        sleep.wait_timeout(Duration::from_millis(remaining.as_millis() as u64));
    }
}
struct State {
    stop: bool,
    swap: i32,
    delay: i32,
    target_hz: u64,
    tick_scalar: u32,
    unbounded: bool,
    queued: bool,
}
pub(super) struct Pacing {
    state: Mutex<State>,
    changed: Condvar,
    worker: Mutex<Option<JoinHandle<()>>>,
}
impl Pacing {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(State {
                stop: false,
                swap: 1,
                delay: 0,
                target_hz: 60,
                tick_scalar: 100,
                unbounded: false,
                queued: true,
            }),
            changed: Condvar::new(),
            worker: Mutex::new(None),
        })
    }
    pub fn start(self: &Arc<Self>, manager: Weak<super::DisplayManager>) -> std::io::Result<()> {
        let pacing = self.clone();
        #[cfg(any(test, feature = "test-support"))]
        super::test_support::check_pacing_spawn()?;
        let sleep = TimePointEvent::new()?;
        let worker = std::thread::Builder::new()
            .name("display-vsync".into())
            .spawn(move || {
                // Run the compositor clock above normal thread priority.
                thread_priority::set_current_above_normal();
                let mut previous = Instant::now();
                let mut accumulated = Duration::ZERO;
                loop {
                    let now = Instant::now();
                    let elapsed = now.duration_since(previous);
                    previous = now;
                    let mut state = pacing.state.lock().unwrap();
                    if state.stop {
                        break;
                    }
                    let period = Duration::from_nanos(
                        (1_000_000_000 / state.target_hz) * 100 / state.tick_scalar as u64,
                    );
                    let unbounded = state.swap == 0;
                    if !unbounded {
                        accumulated = accumulated.saturating_add(elapsed);
                    }
                    let tick = unbounded || accumulated >= period;
                    let compose = tick && (unbounded || state.delay == 0);
                    if tick && !unbounded {
                        state.delay = state.delay.wrapping_sub(1);
                    }
                    drop(state);
                    if tick {
                        let Some(manager) = manager.upgrade() else {
                            break;
                        };
                        if compose {
                            manager.compose();
                        }
                        manager.signal_vsync();
                        drop(manager);
                    }
                    let mut state = pacing.state.lock().unwrap();
                    if state.stop {
                        break;
                    }
                    if compose && !unbounded {
                        state.delay = (state.swap - 1).max(0);
                    }
                    if unbounded {
                        if state.queued {
                            state.queued = false;
                        } else {
                            state = pacing
                                .changed
                                .wait_timeout(state, Duration::from_millis(17))
                                .unwrap()
                                .0;
                            state.queued = false;
                        }
                        previous = Instant::now();
                    } else {
                        let period = if state.swap == 0 {
                            Duration::from_nanos(1)
                        } else {
                            period
                        };
                        drop(state);
                        if tick {
                            accumulated = accumulated
                                .saturating_sub(period)
                                .min(period.saturating_mul(3));
                        }
                        sleep_until_frame(&sleep, previous + period.saturating_sub(accumulated));
                    }
                }
            })?;
        *self.worker.lock().unwrap() = Some(worker);
        Ok(())
    }
    pub fn configure(
        &self,
        target_hz: u64,
        tick_scalar: u32,
        unbounded: bool,
    ) -> Result<(), jinnxd_ipc::ServiceFault> {
        if target_hz == 0 || tick_scalar == 0 {
            return Err(super::parcel::fault(
                "invalid guest display pacing configuration",
            ));
        }
        let mut s = self.state.lock().unwrap();
        s.target_hz = target_hz;
        s.tick_scalar = tick_scalar;
        s.unbounded = unbounded;
        if unbounded {
            s.swap = 0;
            s.queued = true;
        }
        self.changed.notify_all();
        Ok(())
    }
    pub(super) fn unbounded(&self) -> bool {
        self.state.lock().unwrap().unbounded
    }
    pub fn queued(&self) {
        let mut s = self.state.lock().unwrap();
        s.queued = true;
        if s.swap == 0 {
            self.changed.notify_all();
        }
    }
    pub fn frame(&self, interval: i32) {
        let mut s = self.state.lock().unwrap();
        s.swap = if s.unbounded { 0 } else { interval };
        if s.swap == 0 {
            s.queued = true;
            self.changed.notify_all();
        }
    }
    pub fn stop(&self) {
        self.state.lock().unwrap().stop = true;
        self.changed.notify_all();
        if let Some(worker) = self.worker.lock().unwrap().take()
            && worker.thread().id() != std::thread::current().id()
        {
            let _ = worker.join();
        }
    }
}
