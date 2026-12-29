const NANOSECONDS_PER_SECOND: i64 = 1_000_000_000;

pub(super) struct Counter {
    pub(super) frequency: i64,
    pub(super) epoch: i64,
}

impl Counter {
    pub(super) fn deadline(
        &self,
        now: i64,
        timeout: i64,
        adjust: impl FnOnce(i64, i64) -> i64,
    ) -> u64 {
        let point = now.wrapping_add(nanoseconds_to_host_ticks(timeout, self.frequency));
        // Signed addition overflow is clamped before host adjustment.
        let point = adjust(if point < now { i64::MAX } else { point }, timeout);
        let relative = point.saturating_sub(self.epoch).max(0) as u128;
        (relative * NANOSECONDS_PER_SECOND as u128)
            .div_ceil(self.frequency as u128)
            .min(u128::from(u64::MAX)) as u64
    }
}

pub(super) fn nanoseconds_to_host_ticks(ns: i64, frequency: i64) -> i64 {
    // The remainder term adds frequency - 1, not the divisor's 1e9 - 1, so a
    // sub-tick remainder can round down; products wrap on overflow. For counters up to
    // 1 GHz the error is under one host tick.
    let ns_div = ns / NANOSECONDS_PER_SECOND;
    let ns_mod = ns % NANOSECONDS_PER_SECOND;
    let tick_div = frequency / NANOSECONDS_PER_SECOND;
    let tick_mod = frequency % NANOSECONDS_PER_SECOND;
    let base = ns_mod
        .wrapping_mul(tick_mod)
        .wrapping_add(frequency)
        .wrapping_sub(1)
        / NANOSECONDS_PER_SECOND;
    ns_div
        .wrapping_mul(tick_div)
        .wrapping_mul(NANOSECONDS_PER_SECOND)
        .wrapping_add(ns_div.wrapping_mul(tick_mod))
        .wrapping_add(ns_mod.wrapping_mul(tick_div))
        .wrapping_add(base)
}

#[cfg(any(target_os = "windows", test))]
pub(super) struct Phase {
    pub(super) granularity_ns: i64,
    pub(super) granularity_ticks: i64,
    pub(super) last_ticks: i64,
}

#[cfg(any(target_os = "windows", test))]
impl Phase {
    pub(super) fn adjust(&self, point: i64, timeout: i64) -> i64 {
        if point == i64::MAX {
            return point;
        }
        let remainder = timeout % self.granularity_ns;
        if (remainder < 50_000 || remainder > self.granularity_ns - 50_000) && timeout > 50_000 {
            let delta = point.wrapping_sub(self.last_ticks);
            let low = self.last_ticks.wrapping_add(
                (delta / self.granularity_ticks).wrapping_mul(self.granularity_ticks),
            );
            let high = self.last_ticks.wrapping_add(
                (delta.wrapping_add(self.granularity_ticks).wrapping_sub(1)
                    / self.granularity_ticks)
                    .wrapping_mul(self.granularity_ticks),
            );
            if point.wrapping_sub(low) < self.granularity_ticks / 4 {
                low
            } else {
                high
            }
        } else {
            point
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_tick_rounding_adds_frequency_and_wraps() {
        assert_eq!(nanoseconds_to_host_ticks(1, 10_000_000), 0);
        assert_eq!(nanoseconds_to_host_ticks(105, 10_000_000), 1);
        assert_eq!(
            nanoseconds_to_host_ticks(1_000_000_001, 24_000_000),
            24_000_000
        );
        assert_eq!(nanoseconds_to_host_ticks(i64::MAX, 1_000_000_000), i64::MAX);
        assert_eq!(nanoseconds_to_host_ticks(i64::MAX, 2_000_000_000), -1);
    }

    #[test]
    fn absolute_host_epoch_controls_overflow_deadline() {
        let counter = Counter {
            frequency: 1_000_000_000,
            epoch: i64::MAX - 100,
        };
        assert_eq!(counter.deadline(i64::MAX - 50, 100, |point, _| point), 100);
        let counter = Counter {
            frequency: 10_000_000,
            epoch: 20_000,
        };
        assert_eq!(counter.deadline(20_000, 105, |point, _| point), 100);
        assert_eq!(counter.deadline(20_001, 105, |point, _| point), 200);
        assert_eq!(
            counter.deadline(20_000, i64::MAX, |point, _| point),
            9_223_372_036_854_775_800
        );
    }

    #[test]
    fn windows_alignment_checks_strict_bias_and_quarter_ticks() {
        let phase = Phase {
            granularity_ns: 500_000,
            granularity_ticks: 5_000,
            last_ticks: 10_000,
        };
        assert_eq!(phase.adjust(16_249, 500_000), 15_000);
        assert_eq!(phase.adjust(16_250, 500_000), 20_000);
        assert_eq!(phase.adjust(16_000, 50_000), 16_000);
        assert_eq!(phase.adjust(16_000, 50_001), 16_000);
        assert_eq!(phase.adjust(16_000, 549_999), 15_000);
        assert_eq!(phase.adjust(16_000, 550_000), 16_000);
        assert_eq!(phase.adjust(16_000, 450_000), 16_000);
        assert_eq!(phase.adjust(16_000, 450_001), 15_000);
        assert_eq!(phase.adjust(i64::MAX, 500_000), i64::MAX);
    }

    #[test]
    fn alignment_uses_absolute_phase_and_clamp_skips_adjustment() {
        let counter = Counter {
            frequency: 10_000_000,
            epoch: 16_000,
        };
        let phase = Phase {
            granularity_ns: 500_000,
            granularity_ticks: 5_000,
            last_ticks: 10_000,
        };
        assert_eq!(
            counter.deadline(16_000, 500_000, |point, timeout| phase
                .adjust(point, timeout)),
            400_000
        );
        let counter = Counter {
            frequency: 1_000_000_000,
            epoch: i64::MAX - 10,
        };
        assert_eq!(
            counter.deadline(i64::MAX - 10, 500_000, |point, timeout| phase
                .adjust(point, timeout)),
            10
        );
    }
}
