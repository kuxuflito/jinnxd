//! Spin waits made of pause batches measured in normalized yields, so a spin
//! lasts about as long on every CPU whatever its pause instruction costs.
use std::{sync::OnceLock, time::Instant};

mod host;

/// The duration one normalized yield lasts.
const NORMALIZED_YIELD_NS: f64 = 37.0;
/// The target maximum for one spin iteration.
const MAX_SPIN_NS: f64 = 272.0;
/// Normalized yields per check of a timed spin wait.
const SPIN_WAIT_YIELDS: u32 = 5;
/// Pause instructions timed to measure one pause.
const CALIBRATION_PAUSES: u32 = 1_000;

#[derive(Clone, Copy)]
struct Calibration {
    pauses_per_yield: u32,
    max_normalized_yields: u32,
}
/// What spins take from the host: the pause calibration, which also supplies
/// the adaptive spin cap, and whether the process runs on one processor.
struct SpinHost {
    calibration: Calibration,
    single_processor: bool,
}
/// The host measurement, taken once per process.
fn spin_host() -> &'static SpinHost {
    static SPIN_HOST: OnceLock<SpinHost> = OnceLock::new();
    SPIN_HOST.get_or_init(|| SpinHost {
        calibration: measure_calibration(),
        single_processor: host::is_single_processor(),
    })
}
/// Times pause instructions to fit them to a normalized yield.
fn measure_calibration() -> Calibration {
    let start = Instant::now();
    for _ in 0..CALIBRATION_PAUSES {
        std::hint::spin_loop();
    }
    let pause_ns =
        (start.elapsed().as_nanos() as f64 / f64::from(CALIBRATION_PAUSES)).clamp(0.1, MAX_SPIN_NS);
    let pauses_per_yield = ((NORMALIZED_YIELD_NS / pause_ns + 0.5) as u32).max(1);
    Calibration {
        pauses_per_yield,
        max_normalized_yields: ((MAX_SPIN_NS / (f64::from(pauses_per_yield) * pause_ns) + 0.5)
            as u32)
            .max(1),
    }
}

/// Measures the host ahead of the first wait that spins, so that a thread
/// whose waits must be short does not pay for it.
pub(super) fn calibrate_spins() {
    spin_host();
}

fn normalized_yields(count: u32) {
    spin_host().calibration.spin(count);
}
impl Calibration {
    fn spin(self, count: u32) {
        for _ in 0..count * self.pauses_per_yield {
            std::hint::spin_loop();
        }
    }
}

/// Spins until `time_point`.
pub fn spin_wait_until_time_point(time_point: Instant) {
    while Instant::now() < time_point {
        normalized_yields(SPIN_WAIT_YIELDS);
    }
}

/// The state of one adaptive spin: ten exponentially longer spins, then
/// alternating yields and capped spins; a single-processor host only yields.
/// It never sleeps for a timer interval. Copying an unused value
/// starts an independent wait; waits that block on an event do not advance
/// it.
#[derive(Clone, Copy)]
pub struct SpinWait {
    count: u32,
    calibration: Calibration,
    single_processor: bool,
}
impl Default for SpinWait {
    /// A wait that has not spun yet. The pause calibration and whether the
    /// process runs on one processor are measured once per process: the
    /// second asks the system for the process's CPU affinity and quota (on
    /// Linux the cgroup CPU quota, on Windows the job object's CPU rate),
    /// too costly for each wait. A change to them takes effect at the next
    /// process start.
    fn default() -> Self {
        let host = spin_host();
        Self {
            count: 0,
            calibration: host.calibration,
            single_processor: host.single_processor,
        }
    }
}
impl SpinWait {
    /// Spin or yield once. This policy never sleeps for a timer interval.
    pub fn spin_once(&mut self) {
        const YIELD_THRESHOLD: u32 = 10;
        const SLEEP_ZERO_YIELD_PERIOD: u32 = 5;
        if self.single_processor
            || (self.count >= YIELD_THRESHOLD && (self.count - YIELD_THRESHOLD).is_multiple_of(2))
        {
            let yields = if self.count >= YIELD_THRESHOLD {
                (self.count - YIELD_THRESHOLD) / 2
            } else {
                self.count
            };
            if yields % SLEEP_ZERO_YIELD_PERIOD == SLEEP_ZERO_YIELD_PERIOD - 1 {
                host::sleep_zero();
            } else {
                host::yield_thread();
            }
        } else {
            let cap = self.calibration.max_normalized_yields;
            let spins = if self.count <= 30 {
                (1 << self.count).min(cap)
            } else {
                cap
            };
            self.calibration.spin(spins);
        }
        self.count = if self.count == i32::MAX as u32 {
            YIELD_THRESHOLD
        } else {
            self.count + 1
        };
    }
    /// The spin phase before an event wait blocks: `spin_once`, then check
    /// `ready`, until the spin count is spent. Returns whether
    /// `ready` held; on `false` the caller blocks.
    pub fn spin_before_wait(mut self, mut ready: impl FnMut() -> bool) -> bool {
        /// Spins before blocking on a single-processor host.
        const SINGLE_PROCESSOR_SPIN_COUNT: u32 = 1;
        /// Spins before blocking on other hosts.
        const SPIN_BEFORE_WAIT_COUNT: u32 = 35;
        let spin_count = if self.single_processor {
            SINGLE_PROCESSOR_SPIN_COUNT
        } else {
            SPIN_BEFORE_WAIT_COUNT
        };
        while self.count < spin_count {
            self.spin_once();
            if ready() {
                return true;
            }
        }
        false
    }
}
