//! Sleeps that reach a time point more closely than a millisecond wait:
//! through the host's precise timer (nanosleep on Linux; on Windows whole
//! milliseconds on an event, then the granular timer), and spin waits for the
//! last stretch.
mod event;
#[cfg(not(windows))]
mod nanosleep;
mod spin;
#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "Windows timer APIs require native handles and pointer calls"
)]
mod windows;

#[cfg(not(windows))]
use nanosleep as platform;
#[cfg(windows)]
use windows as platform;

pub use event::AutoResetEvent;
pub use spin::{SpinWait, spin_wait_until_time_point};
use std::{
    io,
    sync::Arc,
    time::{Duration, Instant},
};

/// The event one thread sleeps on between time points. Only the timer and
/// the owner's own timeouts end its waits.
pub struct TimePointEvent {
    event: Arc<AutoResetEvent>,
    timer: platform::Timer,
}

impl TimePointEvent {
    pub fn new() -> io::Result<Self> {
        spin::calibrate_spins();
        Ok(Self {
            event: Arc::new(AutoResetEvent::default()),
            timer: platform::Timer::new()?,
        })
    }

    /// Sleeps up to the closest point before `time_point` the host allows.
    pub fn sleep_until_time_point(&self, time_point: Instant) {
        self.timer.sleep_until_time_point(&self.event, time_point);
    }

    /// Waits on the event for at most `timeout`.
    pub fn wait_timeout(&self, timeout: Duration) {
        self.event.wait_timeout(timeout);
    }
}
