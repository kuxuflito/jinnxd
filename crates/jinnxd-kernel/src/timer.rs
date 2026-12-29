use std::collections::BTreeMap;

mod clock;
pub(crate) mod platform;

pub const DEFAULT_TIME_INCREMENT_NS: u64 = 105;

/// Cancellation removes the registered invocation. Equal deadlines fire in
/// insertion order.
pub(crate) struct TimerQueue<T> {
    next_sequence: u64,
    pending: BTreeMap<(u64, u64), T>,
}

impl<T> Default for TimerQueue<T> {
    fn default() -> Self {
        Self {
            next_sequence: 0,
            pending: BTreeMap::new(),
        }
    }
}

impl<T> TimerQueue<T> {
    pub(crate) fn schedule(&mut self, deadline: u64, value: T) -> (u64, u64) {
        let key = (deadline, self.next_sequence);
        self.next_sequence = self
            .next_sequence
            .checked_add(1)
            .expect("timer sequence exhausted");
        self.pending.insert(key, value);
        key
    }
    pub(crate) fn cancel(&mut self, key: (u64, u64)) {
        self.pending.remove(&key);
    }
    pub(crate) fn next_deadline(&self) -> Option<u64> {
        self.pending.first_key_value().map(|(key, _)| key.0)
    }
    pub(crate) fn pop_due(&mut self, now: u64) -> Option<T> {
        if self.next_deadline()? > now {
            return None;
        }
        self.pending.pop_first().map(|(_, value)| value)
    }
}
