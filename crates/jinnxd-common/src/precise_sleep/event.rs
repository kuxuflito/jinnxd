use std::{
    sync::{Condvar, Mutex},
    time::{Duration, Instant},
};

/// A signal that releases one wait and then resets itself.
#[derive(Default)]
pub struct AutoResetEvent {
    signalled: Mutex<bool>,
    changed: Condvar,
}

impl AutoResetEvent {
    pub fn set(&self) {
        *self.signalled.lock().unwrap() = true;
        self.changed.notify_one();
    }

    pub fn wait(&self) {
        let mut signalled = self.signalled.lock().unwrap();
        while !*signalled {
            signalled = self.changed.wait(signalled).unwrap();
        }
        *signalled = false;
    }

    /// Returns true if the event was signalled within `timeout`; a zero
    /// timeout only takes a pending signal.
    pub fn wait_timeout(&self, timeout: Duration) -> bool {
        let deadline = Instant::now().checked_add(timeout);
        let mut signalled = self.signalled.lock().unwrap();
        while !*signalled {
            let remaining = match deadline {
                Some(deadline) => deadline.saturating_duration_since(Instant::now()),
                None => timeout,
            };
            if remaining.is_zero() {
                return false;
            }
            signalled = self.changed.wait_timeout(signalled, remaining).unwrap().0;
        }
        *signalled = false;
        true
    }
}
