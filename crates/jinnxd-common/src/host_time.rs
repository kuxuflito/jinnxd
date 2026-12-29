//! The host monotonic clock behind the emulator's hot clock reads.
//!
//! The clock is CLOCK_MONOTONIC on Linux and the performance counter (QPC) on
//! Windows, at that clock's rate. On Linux x86-64 hosts whose CLOCK_MONOTONIC is a
//! system call (an HPET or ACPI PM clocksource), it reads the invariant TSC
//! through a calibrated mapping that tracks CLOCK_MONOTONIC instead.
use std::time::Duration;

#[expect(unsafe_code, reason = "the operating system clock calls")]
mod os;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[expect(
    unsafe_code,
    reason = "the TSC and CPUID reads and the calibration's CPU affinity calls"
)]
mod tsc;

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
use os as source;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use tsc as source;

/// A point on the host monotonic clock, in nanoseconds of that clock.
///
/// Readings are monotonic across threads. On Linux the value follows
/// CLOCK_MONOTONIC.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HostInstant(u64);

impl HostInstant {
    /// Never panics or unwinds and uses no floating point, so translated
    /// guest code may read it under the guest's floating-point mode. The
    /// first call selects the source (about 20 ms where the TSC is
    /// calibrated); later calls lock only to renew a thread's TSC segment,
    /// once per second.
    #[inline]
    pub fn now() -> Self {
        Self(source::now())
    }

    /// Nanoseconds since the host clock's origin.
    pub fn as_nanos(self) -> u64 {
        self.0
    }

    #[inline]
    pub fn elapsed(self) -> Duration {
        Self::now().duration_since(self)
    }

    /// Zero when `earlier` is later than `self`, as `Instant::duration_since`.
    #[inline]
    pub fn duration_since(self, earlier: Self) -> Duration {
        Duration::from_nanos(self.0.saturating_sub(earlier.0))
    }

    pub fn checked_add(self, duration: Duration) -> Option<Self> {
        u64::try_from(duration.as_nanos())
            .ok()
            .and_then(|nanoseconds| self.0.checked_add(nanoseconds))
            .map(Self)
    }
}

impl std::ops::Add<Duration> for HostInstant {
    type Output = Self;

    /// Panics on overflow, as `Instant + Duration`.
    fn add(self, duration: Duration) -> Self {
        self.checked_add(duration)
            .expect("overflow when adding duration to host instant")
    }
}

#[cfg(test)]
mod tests;
