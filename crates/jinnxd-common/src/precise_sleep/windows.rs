//! Windows precise sleep: one timer thread raises the clock resolution,
//! wakes on every clock tick and signals waiters whose time point falls
//! before the next tick.
use super::AutoResetEvent;
use std::{
    io,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use windows_sys::{
    Wdk::System::SystemInformation::NtQueryTimerResolution,
    Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_HIGHEST},
};

/// The finest clock resolution requested, in 100 ns units.
const MINIMUM_GRANULARITY: u32 = 5_000;

#[link(name = "ntdll")]
unsafe extern "system" {
    fn NtSetTimerResolution(resolution: u32, set: u8, current: *mut u32) -> i32;
    fn NtDelayExecution(alertable: u8, interval: *const i64) -> i32;
}

fn set_timer_resolution(resolution: u32) {
    let mut current = 0;
    // SAFETY: `current` is one writable u32 the call writes before it returns.
    unsafe { NtSetTimerResolution(resolution, 1, &mut current) };
}

struct Waiting {
    signal: Arc<AutoResetEvent>,
    time_point: Instant,
}

struct TimerState {
    last_tick: Instant,
    waiting: Vec<Waiting>,
}

struct GranularTimer {
    granularity_ns: i64,
    state: Mutex<TimerState>,
}

impl GranularTimer {
    /// The process-wide timer, started on first use.
    fn instance() -> io::Result<Arc<Self>> {
        static INSTANCE: Mutex<Option<Arc<GranularTimer>>> = Mutex::new(None);
        let mut instance = INSTANCE.lock().unwrap();
        if let Some(timer) = &*instance {
            return Ok(timer.clone());
        }
        let resolution = Self::resolution();
        let timer = Arc::new(Self {
            granularity_ns: i64::from(resolution) * 100,
            state: Mutex::new(TimerState {
                last_tick: Instant::now(),
                waiting: Vec::new(),
            }),
        });
        let worker = timer.clone();
        std::thread::Builder::new()
            .name("Common.WindowsTimer".into())
            .spawn(move || worker.run(resolution))?;
        *instance = Some(timer.clone());
        Ok(timer)
    }

    /// The resolution to request, in 100 ns units.
    fn resolution() -> u32 {
        let (mut maximum, mut minimum, mut current) = (0, 0, 0);
        // SAFETY: each pointer is an independent writable u32 the call
        // writes before it returns.
        unsafe { NtQueryTimerResolution(&mut maximum, &mut minimum, &mut current) };
        if minimum > 0 {
            let resolution = minimum.max(MINIMUM_GRANULARITY);
            set_timer_resolution(resolution);
            resolution
        } else {
            current
        }
    }

    fn granularity(&self) -> Duration {
        Duration::from_nanos(self.granularity_ns as u64)
    }

    /// Wakes on every clock tick and signals each waiter whose time point
    /// falls before the following tick.
    fn run(&self, resolution: u32) {
        // SAFETY: the pseudo handle names this thread and needs no closing.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST) };
        loop {
            // A negative relative interval waits for the next clock tick.
            let interval = -1i64;
            set_timer_resolution(resolution);
            // SAFETY: `interval` outlives the call, which only reads it.
            unsafe { NtDelayExecution(0, &interval) };
            let now = Instant::now();
            let next_tick = now + self.granularity();
            let mut state = self.state.lock().unwrap();
            state.waiting.retain(|waiting| {
                let due = next_tick > waiting.time_point;
                if due {
                    waiting.signal.set();
                }
                !due
            });
            state.last_tick = now;
        }
    }

    /// Registers `event` for the tick before `time_point`, or returns false
    /// when the next tick is already later.
    fn register(&self, event: &Arc<AutoResetEvent>, time_point: Instant) -> bool {
        let mut state = self.state.lock().unwrap();
        if state.last_tick + self.granularity() > time_point {
            return false;
        }
        state.waiting.push(Waiting {
            signal: event.clone(),
            time_point,
        });
        true
    }

    /// Sleeps until the tick before `time_point`; nothing else signals
    /// `event`, so the timer has removed the registration on wake.
    fn sleep_until_time_point_without_external_signal(
        &self,
        event: &Arc<AutoResetEvent>,
        time_point: Instant,
    ) -> bool {
        if !self.register(event, time_point) {
            return false;
        }
        event.wait();
        true
    }
}

pub(super) struct Timer(Arc<GranularTimer>);

impl Timer {
    pub(super) fn new() -> io::Result<Self> {
        GranularTimer::instance().map(Self)
    }

    pub(super) fn sleep_until_time_point(&self, event: &Arc<AutoResetEvent>, time_point: Instant) {
        self.0
            .sleep_until_time_point_without_external_signal(event, time_point);
    }
}
