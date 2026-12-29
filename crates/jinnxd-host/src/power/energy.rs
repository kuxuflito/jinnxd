//! Power from the kernel's running energy counters.
use super::sysfs::read_number;
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

/// Two samples further apart than this describe mostly time the status bar
/// was hidden, so the later one only starts a new interval.
const LONGEST_INTERVAL: Duration = Duration::from_secs(5);

/// A counter of the microjoules used so far.
pub(super) struct EnergyCounter {
    path: PathBuf,
    /// The value the counter starts again from zero after, where the kernel
    /// names one.
    range: Option<u64>,
    last: Option<(Instant, u64)>,
}

impl EnergyCounter {
    /// The counter at `path`, none when jinnxd may not read it.
    pub(super) fn open(path: PathBuf, range: Option<u64>) -> Option<Self> {
        read_number(&path)?;
        Some(Self {
            path,
            range,
            last: None,
        })
    }

    /// The average power in watts since the last call.
    pub(super) fn watts(&mut self) -> Option<f32> {
        let value = read_number(&self.path)?;
        let now = Instant::now();
        let (then, before) = self.last.replace((now, value))?;
        let elapsed = now - then;
        if elapsed.is_zero() || elapsed > LONGEST_INTERVAL {
            return None;
        }
        let used = match value.checked_sub(before) {
            Some(used) => used,
            None => value + self.range?.checked_sub(before)?,
        };
        Some((used as f64 / 1e6 / elapsed.as_secs_f64()) as f32)
    }
}
