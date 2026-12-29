use std::time::Duration;

const DRAW_INTERVAL: Duration = Duration::from_nanos(1_000_000_000 / 666);
const ATTACHMENT_INTERVAL: Duration = Duration::from_millis(1);

/// Query prediction and draw thresholds for automatic command submission.
#[derive(Clone)]
pub(crate) struct AutoFlush {
    last_flush: Duration,
    draws: u64,
    last_draws: u64,
    pending_query: bool,
    consecutive_queries: usize,
    query_count: usize,
    history: [usize; 3],
    history_index: usize,
    remaining_queries: isize,
    fast: bool,
    waits: [Duration; 20],
    wait_index: usize,
}
impl AutoFlush {
    pub(crate) fn new() -> Self {
        Self {
            last_flush: Duration::ZERO,
            draws: 0,
            last_draws: 0,
            pending_query: false,
            consecutive_queries: 0,
            query_count: 0,
            history: [0; 3],
            history_index: 0,
            remaining_queries: 0,
            fast: false,
            waits: [Duration::ZERO; 20],
            wait_index: 0,
        }
    }
    pub(crate) fn draw_count(&self) -> u64 {
        self.draws
    }
    pub(crate) fn register_flush(&mut self, now: Duration) {
        self.last_flush = now;
        self.last_draws = self.draws;
        self.pending_query = false;
        self.consecutive_queries = 0;
    }
    pub(crate) fn register_query(&mut self) -> bool {
        self.pending_query = true;
        self.consecutive_queries += 1;
        self.remaining_queries -= 1;
        self.history[self.history_index] += 1;
        self.query_count += 1;
        self.query_count == 32
    }
    pub(crate) fn remaining_queries(&mut self) -> usize {
        if self.remaining_queries <= 0 {
            self.remaining_queries = 16;
        }
        let remaining = self.remaining_queries as usize;
        if self.query_count < 32 {
            remaining.min(32 - self.query_count)
        } else {
            remaining
        }
    }
    pub(crate) fn register_draw(&mut self) {
        self.draws = self.draws.wrapping_add(1);
    }
    pub(crate) fn should_flush_draw(&mut self, now: impl FnOnce() -> Duration) -> bool {
        if self.fast && self.draws == self.last_draws {
            self.last_flush = now();
            return false;
        }
        self.draw_deadline()
            .is_some_and(|deadline| now() > deadline)
    }
    pub(crate) fn attachment_change(&mut self, now: impl FnOnce() -> Duration) -> bool {
        self.query_count = 0;
        if self.consecutive_queries > 10 {
            return true;
        }
        self.consecutive_queries = 0;
        let draws = self.draws.wrapping_sub(self.last_draws) as i64;
        if draws < 10 {
            if draws == 0 {
                self.last_flush = now();
            }
            return false;
        }
        now() > self.last_flush + ATTACHMENT_INTERVAL
    }
    pub(crate) fn should_flush_query(&self) -> bool {
        self.pending_query
    }
    pub(crate) fn draw_deadline(&self) -> Option<Duration> {
        (self.fast && (self.draws.wrapping_sub(self.last_draws) as i64) >= 10)
            .then(|| self.last_flush + DRAW_INTERVAL)
    }
    pub(crate) fn present_wait(&mut self, wait: Duration) {
        self.waits[self.wait_index] = wait;
        self.wait_index = (self.wait_index + 1) % self.waits.len();
        let average = self.waits.iter().copied().sum::<Duration>() / self.waits.len() as u32;
        if if self.fast {
            average < Duration::from_nanos(100_000)
        } else {
            average > DRAW_INTERVAL
        } {
            self.fast = !self.fast;
            log::debug!(target: "Gpu", "Switched fast flush mode: ({})", self.fast);
        }
        self.present();
    }
    pub(crate) fn present(&mut self) {
        self.history_index = (self.history_index + 1) % self.history.len();
        self.remaining_queries = (self.history.iter().copied().max().unwrap() + 10) as isize;
        self.history[self.history_index] = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn first_query_threshold_resets_at_attachment_change_only() {
        let mut counter = AutoFlush::new();
        for _ in 0..31 {
            assert!(!counter.register_query());
        }
        assert!(counter.register_query());
        counter.register_flush(Duration::ZERO);
        for _ in 0..32 {
            assert!(!counter.register_query());
        }
        assert!(counter.attachment_change(|| panic!("consecutive queries do not read time")));
        counter.register_flush(Duration::ZERO);
        for _ in 0..31 {
            assert!(!counter.register_query());
        }
        assert!(counter.register_query());
    }
    #[test]
    fn query_prediction_uses_three_frames_and_fallback_sixteen() {
        let mut counter = AutoFlush::new();
        assert_eq!(counter.remaining_queries(), 16);
        for _ in 0..40 {
            counter.register_query();
        }
        counter.present();
        assert_eq!(counter.remaining_queries(), 50);
        counter.present();
        counter.present();
        counter.present();
        assert_eq!(counter.remaining_queries(), 10);
        for _ in 0..10 {
            counter.register_query();
        }
        assert_eq!(counter.remaining_queries(), 16);
    }
    #[test]
    fn attachment_and_fast_draw_flushes_require_ten_draws() {
        let mut counter = AutoFlush::new();
        assert!(!counter.attachment_change(|| Duration::from_secs(1)));
        assert_eq!(counter.last_flush, Duration::from_secs(1));
        assert!(!counter.should_flush_draw(|| panic!("disabled fast flush does not read time")));
        counter.present_wait(DRAW_INTERVAL + Duration::from_millis(100));
        assert!(!counter.should_flush_draw(|| Duration::from_secs(1)));
        for _ in 0..9 {
            counter.register_draw();
        }
        assert!(!counter.should_flush_draw(|| panic!("nine prior draws do not read time")));
        assert!(
            !counter.attachment_change(|| panic!("subthreshold signed draws do not read time"))
        );
        counter.register_draw();
        assert!(!counter.should_flush_draw(|| Duration::from_secs(1)));
        assert!(counter.should_flush_draw(|| Duration::from_secs(1)
            + DRAW_INTERVAL
            + Duration::from_nanos(1)));
        counter.register_flush(Duration::from_secs(1));
        for _ in 0..10 {
            counter.register_draw();
        }
        assert_eq!(
            counter.draw_deadline(),
            Some(Duration::from_secs(1) + DRAW_INTERVAL)
        );
        assert!(counter.attachment_change(|| Duration::from_secs(1) + Duration::from_millis(2)));

        counter.draws = u64::MAX;
        counter.register_flush(Duration::ZERO);
        counter.register_draw();
        assert_eq!(counter.draw_count(), 0);
        assert!(
            !counter.should_flush_draw(|| panic!("wrapped one-draw interval does not read time"))
        );
        assert!(
            !counter.attachment_change(|| panic!("subthreshold signed draws do not read time"))
        );
        counter.draws = counter.last_draws.wrapping_add(1 << 63);
        assert!(
            !counter
                .should_flush_draw(|| panic!("negative signed draw interval does not read time"))
        );
        assert!(
            !counter.attachment_change(|| panic!("subthreshold signed draws do not read time"))
        );
    }
}
