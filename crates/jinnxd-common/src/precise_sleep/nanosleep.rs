//! Linux precise sleep: one nanosleep that ends shortly before the time point.
use super::AutoResetEvent;
use std::{
    io,
    sync::Arc,
    time::{Duration, Instant},
};

/// How long before the time point the sleep is asked to end. Without timer
/// slack a sleeping thread runs up to about 0.1 ms after its timer, the wake
/// of an idle core included.
const WAKE_LATENCY: Duration = Duration::from_micros(100);

/// Lets the calling thread's timers fire on time: by default Linux may delay
/// each by 50 µs to join it with another. A refused change keeps the delay.
#[cfg(target_os = "linux")]
#[expect(unsafe_code, reason = "the timer slack is set by prctl")]
fn remove_timer_slack() {
    // SAFETY: this option changes only the calling thread's timer slack.
    unsafe { libc::prctl(libc::PR_SET_TIMERSLACK, 1 as libc::c_ulong) };
}
#[cfg(not(target_os = "linux"))]
fn remove_timer_slack() {}

pub(super) struct Timer;

impl Timer {
    pub(super) fn new() -> io::Result<Self> {
        Ok(Self)
    }

    pub(super) fn sleep_until_time_point(&self, _: &Arc<AutoResetEvent>, time_point: Instant) {
        // The slack belongs to the sleeping thread, which need not be the one
        // that made the timer.
        remove_timer_slack();
        let ahead = time_point.saturating_duration_since(Instant::now());
        if let Some(sleep) = ahead.checked_sub(WAKE_LATENCY) {
            std::thread::sleep(sleep);
        }
    }
}
