//! Producer pacing at the command queue cap.
//!
//! `JINNXD_GAL_QUEUE_CAP` sets the cap in GAL commands outstanding ahead of
//! the render thread, ignoring surrounding whitespace. Unset, empty, `0`, a
//! negative or an invalid value leave it off, so only the ring bounds the
//! queue; `1` selects 500, the cap tuned for the Steam Deck; a larger value is
//! the cap, at most the ring bound.
//!
//! Off by default: on desktop GPUs the ring bound alone measures no slower.
//! The Steam Deck has not been measured without the cap; the variable exists
//! for that comparison and is removed once it is made.
use std::{
    cell::Cell,
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::{Duration, Instant},
};

/// The cap `1` selects: the value tuned for the Steam Deck.
const DECK_CAP: u64 = 500;
const CAP_WAIT: Duration = Duration::from_millis(100);
const RECHECK: Duration = Duration::from_millis(1);

/// The cap `value` of `JINNXD_GAL_QUEUE_CAP` selects; zero is off.
pub(super) fn parse_cap(value: Option<&str>, slots: u64) -> u64 {
    match value.map(str::trim) {
        None => 0,
        Some("1") => DECK_CAP,
        Some(value) => value
            .parse::<i32>()
            .ok()
            .filter(|&cap| cap > 1)
            .map_or(0, |cap| (cap as u64).min(slots - 1)),
    }
}

pub(super) struct ProducerPacing {
    cap: u64,
    /// The producer is waiting for queue space.
    throttled: AtomicBool,
    /// The consumer is waiting for deferred program generation. The physical
    /// ring bound continues to apply while the pacing cap is lifted.
    consumer_waits: AtomicBool,
}
impl ProducerPacing {
    pub(super) fn new(cap: u64) -> Self {
        Self {
            cap,
            throttled: AtomicBool::new(false),
            consumer_waits: AtomicBool::new(false),
        }
    }
    /// The outstanding count from which a send checks pacing: the cap, or
    /// `bound` when pacing is off.
    pub(super) fn limit(&self, bound: u64) -> u64 {
        if self.cap > 0 {
            self.cap.min(bound)
        } else {
            bound
        }
    }
    /// After the consumer completed a command with `remaining` outstanding:
    /// a throttled producer, which `wake` unparks, resumes at half the cap.
    #[inline]
    pub(super) fn consumed(&self, remaining: u64, wake: impl FnOnce()) {
        if self.throttled.load(Ordering::Acquire) && remaining <= self.cap / 2 {
            wake();
        }
    }
    /// Run the consumer's wait for a deferred-generation program with the
    /// pacing cap lifted.
    pub(super) fn while_consumer_waits<T>(&self, wait: impl FnOnce() -> T) -> T {
        self.consumer_waits.store(true, Ordering::Release);
        let result = wait();
        self.consumer_waits.store(false, Ordering::Release);
        result
    }
    /// The producer's wait at the cap. `outstanding` reloads the count, zero
    /// once the ring is closed; `consumed` is the consumer's position. After
    /// a wait times out, pacing is suspended until the consumer reaches
    /// `bypass_until`.
    pub(super) fn wait(
        &self,
        outstanding: impl Fn() -> u64,
        consumed: impl Fn() -> u64,
        bypass_until: &Cell<u64>,
    ) {
        if !self.should_throttle(outstanding()) || consumed() < bypass_until.get() {
            return;
        }
        jinnxd_common::blocked_time::while_blocked(|| {
            self.throttle(outstanding, consumed, bypass_until);
        });
    }
    fn throttle(
        &self,
        outstanding: impl Fn() -> u64,
        consumed: impl Fn() -> u64,
        bypass_until: &Cell<u64>,
    ) {
        let start = Instant::now();
        while self.should_throttle(outstanding()) {
            self.throttled.store(true, Ordering::Release);
            // Re-check after publishing the wait, so a consumer that drained
            // in between is not missed.
            if outstanding() < self.cap {
                break;
            }
            // A missed wake-up costs one re-check, never a hang.
            thread::park_timeout(RECHECK);
            if start.elapsed() > CAP_WAIT {
                bypass_until.set(consumed() + self.cap / 2);
                break;
            }
        }
        self.throttled.store(false, Ordering::Release);
    }
    fn should_throttle(&self, outstanding: u64) -> bool {
        self.cap > 0 && outstanding >= self.cap && !self.consumer_waits.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_cap_matches_default_disable_and_physical_bound_rules() {
        for value in [None, Some(""), Some("0"), Some("-1"), Some("invalid")] {
            assert_eq!(parse_cap(value, 10000), 0);
        }
        assert_eq!(parse_cap(Some("1"), 10000), 500);
        assert_eq!(parse_cap(Some("700"), 10000), 700);
        assert_eq!(parse_cap(Some(" 2 "), 10000), 2);
        assert_eq!(parse_cap(Some(" 1 "), 10000), 500);
        assert_eq!(parse_cap(Some("20000"), 10000), 9999);
    }
}
