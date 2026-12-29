use jinnxd_filesystem::SaveClock;
use std::{
    sync::{Arc, Mutex},
    time::Instant,
};

/// FS time shares a monotonic epoch with the save commit timestamp callback.
pub struct FsTime {
    epoch: Instant,
    base_posix_time: Mutex<i64>,
}
impl FsTime {
    pub fn new() -> Self {
        Self {
            epoch: Instant::now(),
            base_posix_time: Mutex::new(0),
        }
    }
    pub fn save_clock(self: &Arc<Self>) -> SaveClock {
        let time = self.clone();
        Arc::new(move || {
            let base = time.base_posix_time.lock().unwrap();
            // A zero base value marks an uninitialized clock.
            (*base != 0).then(|| (*base).wrapping_add(time.elapsed_seconds()))
        })
    }
    pub(super) fn set_current_posix_time(&self, current_time: i64) {
        let mut base = self.base_posix_time.lock().unwrap();
        *base = current_time.wrapping_sub(self.elapsed_seconds());
    }
    fn elapsed_seconds(&self) -> i64 {
        self.epoch.elapsed().as_secs() as i64
    }
}
impl Default for FsTime {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn initial_zero_base_omits_save_timestamp() {
        let time = Arc::new(FsTime::new());
        assert_eq!(time.save_clock()(), None);
    }
    #[test]
    fn save_clock_retains_elapsed_owner_and_wraps_posix() {
        let started = Instant::now();
        let time = Arc::new(FsTime {
            epoch: started.checked_sub(Duration::from_secs(2)).unwrap(),
            base_posix_time: Mutex::new(0),
        });
        let clock = time.save_clock();
        time.set_current_posix_time(i64::MIN);
        drop(time);
        let timestamp = clock().unwrap();
        let bound = started.elapsed().as_secs().saturating_add(1) as i64;
        assert!((0..=bound).contains(&timestamp.wrapping_sub(i64::MIN)));
    }
    #[test]
    fn zero_posix_with_elapsed_base_is_initialized() {
        let started = Instant::now();
        let time = Arc::new(FsTime {
            epoch: started.checked_sub(Duration::from_secs(2)).unwrap(),
            base_posix_time: Mutex::new(0),
        });
        time.set_current_posix_time(0);
        let timestamp = time.save_clock()().unwrap();
        let bound = started.elapsed().as_secs().saturating_add(1) as i64;
        assert!((0..=bound).contains(&timestamp));
    }
}
