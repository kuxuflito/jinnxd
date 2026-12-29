//! An invariant-TSC timeline for Linux hosts whose CLOCK_MONOTONIC is a
//! system call.
//!
//! The timeline maps TSC ticks to CLOCK_MONOTONIC nanoseconds through a chain
//! of linear segments. Each segment begins where the previous one ends, at the
//! time the previous one reaches there, so the mapping is continuous and
//! increasing. When a read passes the end of the latest segment, the next one
//! is fitted to a fresh CLOCK_MONOTONIC sample: its slope is the TSC rate
//! measured since calibration, slewed by at most `MAX_SLEW_PER_MILLION` so
//! that the timeline meets CLOCK_MONOTONIC at the new segment's end. Time
//! never jumps or goes backwards, and its error against CLOCK_MONOTONIC stays
//! bounded instead of accumulating.
//!
//! Every thread keeps a copy of the latest segment. A read loads `STATE`
//! (the check every lazily selected global needs), the thread's copy, an
//! ordered TSC value, and multiplies; it takes the timeline lock only to renew
//! a stale copy, once per segment and thread.
//!
//! The mapping relies on the TSC being invariant (constant rate, counting in
//! every C-state) and synchronized across cores; both are checked before the
//! TSC is selected. A TSC that later falls behind the latest segment (a reset
//! across suspend) or leaves CLOCK_MONOTONIC by more than
//! `MAX_TRACKING_ERROR_NS` (it kept counting through suspend) restarts the
//! chain from the latest time reached.
use super::os;
use std::{
    arch::x86_64::{__cpuid, _mm_lfence, _rdtsc},
    cell::Cell,
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

/// `STATE` before the first read selects the source.
const UNSELECTED: u64 = 0;
/// `STATE` when reads use CLOCK_MONOTONIC.
const OS_CLOCK: u64 = 1;
/// `STATE` from here on is the generation of the latest TSC segment.
const FIRST_GENERATION: u64 = 2;

/// Fixed-point fraction bits of a segment's nanoseconds-per-tick multiplier.
const SHIFT: u32 = 32;
const NANOSECONDS_PER_SECOND: u64 = 1_000_000_000;
/// How long a segment lasts; the timeline meets CLOCK_MONOTONIC once per segment.
const SEGMENT_NS: u64 = NANOSECONDS_PER_SECOND;
/// The first rate estimate's baseline. Later segments measure the rate over
/// the whole run.
const CALIBRATION_NS: u64 = 20_000_000;
/// The largest rate change a segment applies to meet CLOCK_MONOTONIC: the
/// kernel's own frequency adjustment limit.
const MAX_SLEW_PER_MILLION: u64 = 500;
/// A larger difference from CLOCK_MONOTONIC means the TSC did not track it
/// (suspend), and the chain restarts.
const MAX_TRACKING_ERROR_NS: u64 = 1_000_000;
/// A CLOCK_MONOTONIC read at least this slow is a system call; one served
/// in user space by the vDSO takes a few tens of nanoseconds.
const SLOW_OS_CLOCK_NS: u64 = 200;
/// Plausible invariant TSC frequencies.
const MIN_TSC_HZ: u64 = 100_000_000;
const MAX_TSC_HZ: u64 = 10_000_000_000;
/// Bracketing reads per sample; the tightest bracket wins.
const SAMPLE_ATTEMPTS: usize = 4;
/// TSC reads per CPU in the synchronization check.
const SYNCHRONIZATION_ROUNDS: usize = 2_000;

static STATE: AtomicU64 = AtomicU64::new(UNSELECTED);
static TIMELINE: Mutex<Option<Timeline>> = Mutex::new(None);

thread_local! {
    /// This thread's copy of the latest segment.
    static SEGMENT: Cell<Segment> = const { Cell::new(Segment::EMPTY) };
}

/// Current nanoseconds on the CLOCK_MONOTONIC timeline.
#[inline]
pub(super) fn now() -> u64 {
    // STATE carries no data: each thread copies segments under the timeline
    // lock, and LFENCE orders the TSC read after this load.
    let state = STATE.load(Ordering::Relaxed);
    if state == OS_CLOCK {
        return os::now();
    }
    let segment = SEGMENT.get();
    let ticks = read_tsc().wrapping_sub(segment.start);
    if segment.generation == state && ticks < segment.length {
        return segment.time(ticks);
    }
    refresh()
}

/// Selects the source on first use, then renews this thread's segment copy,
/// extending the timeline when the TSC has passed its end.
#[cold]
#[inline(never)]
fn refresh() -> u64 {
    let mut timeline = TIMELINE.lock().unwrap_or_else(PoisonError::into_inner);
    if STATE.load(Ordering::Relaxed) == UNSELECTED {
        *timeline = Timeline::select(invariant_tsc(), os_read_ns(), calibrate);
        if timeline.is_none() {
            STATE.store(OS_CLOCK, Ordering::Relaxed);
        }
    }
    let Some(timeline) = timeline.as_mut() else {
        return os::now();
    };
    let time = timeline.time_at(read_tsc(), sample);
    SEGMENT.set(timeline.segment);
    if STATE.load(Ordering::Relaxed) != timeline.segment.generation {
        STATE.store(timeline.segment.generation, Ordering::Relaxed);
    }
    time
}

/// The TSC, read once every earlier load has completed, as the kernel's
/// vDSO reads it. Linux makes LFENCE dispatch serializing on AMD as well.
#[inline]
fn read_tsc() -> u64 {
    // SAFETY: LFENCE and RDTSC are baseline x86-64 instructions without
    // memory operands; user mode may execute RDTSC on Linux.
    unsafe {
        _mm_lfence();
        _rdtsc()
    }
}

/// CPUID 8000_0007h EDX bit 8: the TSC counts at a constant rate in every
/// P-, C- and T-state.
fn invariant_tsc() -> bool {
    const LEAF: u32 = 0x8000_0007;
    const INVARIANT_TSC: u32 = 1 << 8;
    // SAFETY: CPUID is a baseline x86-64 instruction; leaves beyond the
    // reported maximum are not queried.
    unsafe { __cpuid(0x8000_0000).eax >= LEAF && __cpuid(LEAF).edx & INVARIANT_TSC != 0 }
}

/// The cheapest of a few timed batches of CLOCK_MONOTONIC reads, per read.
fn os_read_ns() -> u64 {
    const BATCHES: usize = 3;
    const READS: u64 = 16;
    (0..BATCHES)
        .map(|_| {
            let start = os::now();
            for _ in 0..READS {
                std::hint::black_box(os::now());
            }
            os::now().saturating_sub(start) / (READS + 1)
        })
        .min()
        .unwrap_or(0)
}

/// One instant on both clocks.
#[derive(Clone, Copy)]
struct Sample {
    tsc: u64,
    nanoseconds: u64,
}

/// The CLOCK_MONOTONIC read with the tightest TSC bracket, paired with the
/// bracket's midpoint.
fn sample() -> Sample {
    let mut best = (
        u64::MAX,
        Sample {
            tsc: 0,
            nanoseconds: 0,
        },
    );
    for _ in 0..SAMPLE_ATTEMPTS {
        let before = read_tsc();
        let nanoseconds = os::now();
        let width = read_tsc().wrapping_sub(before);
        if width < best.0 {
            best = (
                width,
                Sample {
                    tsc: before + width / 2,
                    nanoseconds,
                },
            );
        }
    }
    best.1
}

/// Checks synchronization, then measures the first rate over
/// `CALIBRATION_NS`. Returns the baseline's start and end samples.
fn calibrate() -> Option<(Sample, Sample)> {
    let first = sample();
    if !tsc_synchronized() {
        return None;
    }
    let remaining = CALIBRATION_NS.saturating_sub(os::now().saturating_sub(first.nanoseconds));
    std::thread::sleep(Duration::from_nanos(remaining));
    Some((first, sample()))
}

/// The kernel's TSC warp check, run on every allowed CPU at once: one thread
/// pinned to each CPU verifies that its reading is not below the latest
/// reading another thread published before it.
fn tsc_synchronized() -> bool {
    let Some(cpus) = allowed_cpus() else {
        return false;
    };
    let latest = &AtomicU64::new(0);
    let unsynchronized = &AtomicBool::new(false);
    let started = &AtomicBool::new(false);
    std::thread::scope(|scope| {
        for cpu in cpus {
            let check = move || {
                if !pin_to(cpu) {
                    unsynchronized.store(true, Ordering::Relaxed);
                    return;
                }
                while !started.load(Ordering::Acquire) {
                    std::thread::yield_now();
                }
                for _ in 0..SYNCHRONIZATION_ROUNDS {
                    let published = latest.load(Ordering::Acquire);
                    let tsc = read_tsc();
                    if tsc < published {
                        unsynchronized.store(true, Ordering::Relaxed);
                    }
                    latest.fetch_max(tsc, Ordering::AcqRel);
                }
            };
            if std::thread::Builder::new()
                .name("HostClock.TscCheck".into())
                .spawn_scoped(scope, check)
                .is_err()
            {
                unsynchronized.store(true, Ordering::Relaxed);
            }
        }
        started.store(true, Ordering::Release);
    });
    !unsynchronized.load(Ordering::Relaxed)
}

/// The CPUs this thread may run on; threads it starts inherit them.
fn allowed_cpus() -> Option<Vec<usize>> {
    // SAFETY: cpu_set_t is plain data; all zeroes is the empty set.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: sched_getaffinity writes one cpu_set_t of the size passed.
    if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), &mut set) } != 0 {
        return None;
    }
    Some(
        (0..libc::CPU_SETSIZE as usize)
            // SAFETY: CPU_ISSET reads one bit of the initialized set below
            // CPU_SETSIZE.
            .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
            .collect(),
    )
}

/// Restricts the calling thread to `cpu`.
fn pin_to(cpu: usize) -> bool {
    // SAFETY: as in `allowed_cpus`.
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    // SAFETY: CPU_SET writes one bit of the initialized set; `cpu` comes
    // from that set's range.
    unsafe { libc::CPU_SET(cpu, &mut set) };
    // SAFETY: sched_setaffinity reads one cpu_set_t of the size passed and
    // changes only the calling thread.
    unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) == 0 }
}

/// `ticks * multiplier`, with the multiplier's fraction bits removed.
#[inline]
fn scale(ticks: u64, multiplier: u64) -> u64 {
    ((u128::from(ticks) * u128::from(multiplier)) >> SHIFT) as u64
}

/// Nanoseconds per tick, scaled by 2^SHIFT, between two samples; none
/// outside the plausible TSC frequencies.
fn rate_between(earlier: Sample, later: Sample) -> Option<u64> {
    let ticks = later
        .tsc
        .checked_sub(earlier.tsc)
        .filter(|&ticks| ticks != 0)?;
    let nanoseconds = later.nanoseconds.checked_sub(earlier.nanoseconds)?;
    let multiplier = (u128::from(nanoseconds) << SHIFT) / u128::from(ticks);
    let fastest = (u128::from(NANOSECONDS_PER_SECOND) << SHIFT) / u128::from(MAX_TSC_HZ);
    let slowest = (u128::from(NANOSECONDS_PER_SECOND) << SHIFT) / u128::from(MIN_TSC_HZ);
    (fastest..=slowest)
        .contains(&multiplier)
        .then_some(multiplier as u64)
}

/// TSC ticks in `SEGMENT_NS` at `rate`.
fn segment_ticks(rate: u64) -> u64 {
    ((u128::from(SEGMENT_NS) << SHIFT) / u128::from(rate)) as u64
}

/// One linear piece of the timeline.
#[derive(Clone, Copy)]
struct Segment {
    generation: u64,
    /// First TSC tick covered.
    start: u64,
    /// TSC ticks covered; reads at or after `start + length` renew it.
    length: u64,
    /// Nanoseconds at `start`.
    base: u64,
    /// Nanoseconds per tick, scaled by 2^SHIFT.
    multiplier: u64,
}

impl Segment {
    const EMPTY: Self = Self {
        generation: UNSELECTED,
        start: 0,
        length: 0,
        base: 0,
        multiplier: 0,
    };

    #[inline]
    fn time(&self, ticks: u64) -> u64 {
        self.base.wrapping_add(scale(ticks, self.multiplier))
    }
}

/// The segment chain, owned by the timeline lock.
struct Timeline {
    /// The latest segment; every thread renews its copy from here.
    segment: Segment,
    /// The start of the current rate baseline.
    reference: Sample,
    /// The rate measured over that baseline, as a segment multiplier.
    rate: u64,
    /// Timeline nanoseconds minus CLOCK_MONOTONIC nanoseconds after restarts;
    /// zero until the first one.
    offset: i64,
}

impl Timeline {
    /// The TSC timeline when the TSC is invariant, CLOCK_MONOTONIC is slow to
    /// read, and `calibrate` confirms synchronization and a plausible rate.
    /// Otherwise reads stay on CLOCK_MONOTONIC.
    fn select(
        invariant: bool,
        os_read_ns: u64,
        calibrate: impl FnOnce() -> Option<(Sample, Sample)>,
    ) -> Option<Self> {
        if !invariant || os_read_ns < SLOW_OS_CLOCK_NS {
            return None;
        }
        let (reference, start) = calibrate()?;
        let rate = rate_between(reference, start)?;
        Some(Self {
            segment: Segment {
                generation: FIRST_GENERATION,
                start: start.tsc,
                length: segment_ticks(rate),
                base: start.nanoseconds,
                multiplier: rate,
            },
            reference,
            rate,
            offset: 0,
        })
    }

    /// Timeline nanoseconds at `tsc`, a reading taken under the timeline lock.
    /// Extends or restarts the chain when `tsc` lies outside the latest
    /// segment; `sample` is read only then.
    fn time_at(&mut self, tsc: u64, sample: impl FnOnce() -> Sample) -> u64 {
        let segment = self.segment;
        let ticks = tsc.wrapping_sub(segment.start);
        if ticks < segment.length {
            return segment.time(ticks);
        }
        // Every read of this segment returned less than its end time.
        let reached = segment.time(segment.length);
        let sample = sample();
        if tsc < segment.start {
            return self.restart(tsc, sample, reached);
        }
        let end = segment.start.wrapping_add(segment.length);
        let target = i128::from(sample.nanoseconds) + i128::from(self.offset);
        let predicted =
            i128::from(reached) + i128::from(scale(sample.tsc.saturating_sub(end), self.rate));
        if predicted.abs_diff(target) > u128::from(MAX_TRACKING_ERROR_NS) {
            return self.restart(tsc, sample, reached);
        }
        if let Some(rate) = rate_between(self.reference, sample) {
            self.rate = rate;
        }
        let duration = segment_ticks(self.rate);
        let length = sample.tsc.saturating_sub(end) + duration;
        let goal = target + i128::from(scale(duration, self.rate));
        self.publish(Segment {
            generation: segment.generation,
            start: end,
            length,
            base: reached,
            multiplier: slewed(goal - i128::from(reached), length, self.rate),
        });
        self.segment.time(tsc - end)
    }

    /// Starts a new chain at `tsc` from the latest time reached, keeping the
    /// rate and measuring the next one from `sample`.
    fn restart(&mut self, tsc: u64, sample: Sample, reached: u64) -> u64 {
        self.offset = reached.wrapping_sub(sample.nanoseconds) as i64;
        self.reference = sample;
        self.publish(Segment {
            generation: self.segment.generation,
            start: tsc,
            length: sample.tsc.saturating_sub(tsc) + segment_ticks(self.rate),
            base: reached,
            multiplier: self.rate,
        });
        reached
    }

    fn publish(&mut self, segment: Segment) {
        self.segment = Segment {
            generation: segment.generation + 1,
            ..segment
        };
    }
}

/// The multiplier covering `nanoseconds` over `ticks`, within
/// `MAX_SLEW_PER_MILLION` of `rate`.
fn slewed(nanoseconds: i128, ticks: u64, rate: u64) -> u64 {
    let slew = rate * MAX_SLEW_PER_MILLION / 1_000_000;
    ((nanoseconds << SHIFT) / i128::from(ticks))
        .clamp(i128::from(rate - slew), i128::from(rate + slew)) as u64
}

#[cfg(test)]
mod tests;
