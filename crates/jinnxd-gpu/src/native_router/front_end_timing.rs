//! Finds command buffers that hold the GPU front end long enough to delay
//! other channels. The front end runs one channel's buffers at a time on one
//! thread and switches channels only at buffer boundaries, so one slow buffer
//! holds back the buffers of every other channel.
//!
//! Every buffer costs two clock reads. Timing a method costs two more, which
//! cost TotK a tenth of its frame rate on a busy channel, so methods are
//! timed only with Debug messages enabled for the `Gpu` class, and then only
//! while the channel has recently run a buffer of at least
//! `METHOD_TIMING_TRIP` of work. Otherwise a method costs a test of one flag
//! before and after it, and a slow buffer is reported without its slowest
//! method. Work is wall time minus the thread's blocked time
//! (`blocked_time`), so counter waits, host-sync waits, renderer replies and
//! queue backpressure are reported apart from it. A buffer parked on a
//! syncpoint wait does not hold the front end while parked: its work is the
//! sum of the parts that ran.
//!
//! A buffer that spends `BLOCKED_BUFFER` in those waits while other channels
//! have runnable buffers is reported too: guest waits park their channel, so
//! these host waits are where the front end still idles while other work is
//! ready.
use super::MethodContext;
use crate::{ChannelId, Engine};
use jinnxd_common::{blocked_time, host_time::HostInstant};
use std::{fmt, time::Duration};

/// Work in one buffer at which the buffer is reported.
const SLOW_BUFFER: Duration = Duration::from_millis(8);
/// Waits in one buffer at which the buffer is reported when other channels
/// have runnable buffers.
const BLOCKED_BUFFER: Duration = Duration::from_millis(8);
/// Work in one buffer at which the channel's methods start being timed.
const METHOD_TIMING_TRIP: Duration = Duration::from_millis(2);
/// Wall time below which a buffer is neither timed nor reported: its work
/// and its waits are each below both thresholds.
const SHORT_BUFFER_NANOS: u64 = METHOD_TIMING_TRIP.as_nanos() as u64;
const _: () = assert!(
    METHOD_TIMING_TRIP.as_nanos() <= SLOW_BUFFER.as_nanos()
        && METHOD_TIMING_TRIP.as_nanos() <= BLOCKED_BUFFER.as_nanos()
);
/// How long methods stay timed after the channel's last buffer at the trip.
const METHOD_TIMING_WINDOW: Duration = Duration::from_secs(1);
/// Minimum interval between two reports of one channel, whatever their
/// slowest methods, so a scene of slow buffers logs one line per second.
const REPORT_INTERVAL: Duration = Duration::from_secs(1);

/// A host clock reading with the thread's blocked time at that reading.
#[derive(Clone, Copy)]
pub(super) struct Mark {
    at: HostInstant,
    blocked: Duration,
}
impl Mark {
    #[inline]
    pub(super) fn now() -> Self {
        Self {
            at: HostInstant::now(),
            blocked: blocked_time::total(),
        }
    }
    /// The wall time since `start`, split into work and waits.
    #[inline]
    fn since(self, start: Self) -> (Duration, Duration) {
        let wall = self.at.duration_since(start.at);
        let waited = self.blocked.saturating_sub(start.blocked).min(wall);
        (wall - waited, waited)
    }
}

#[derive(Clone, Copy)]
pub(super) struct SlowMethod {
    method: MethodContext,
    work: Duration,
}

/// A buffer whose work reached `SLOW_BUFFER`.
#[derive(Clone, Copy)]
pub(super) struct SlowBuffer {
    /// The buffer's position among the channel's buffers, from 1.
    serial: u64,
    work: Duration,
    waited: Duration,
    /// The slowest method by work; `None` when the channel's methods were not
    /// timed during the buffer.
    slowest: Option<SlowMethod>,
    /// Slow buffers of the channel not reported since the previous report.
    suppressed: u32,
    /// Runnable buffers of other channels when the buffer ended.
    queued_behind: usize,
}

/// A buffer whose waits reached `BLOCKED_BUFFER` while other channels had
/// runnable buffers, without its work reaching `SLOW_BUFFER`.
#[derive(Clone, Copy)]
pub(super) struct BlockedBuffer {
    /// The buffer's position among the channel's buffers, from 1.
    serial: u64,
    waited: Duration,
    /// Blocked buffers of the channel not reported since the previous report.
    suppressed: u32,
    /// Runnable buffers of other channels when the buffer ended.
    queued_behind: usize,
}

/// A buffer the front end reports.
pub(super) enum Report {
    Slow(SlowBuffer),
    Blocked(BlockedBuffer),
}

/// One channel's report interval.
#[derive(Default)]
struct ReportInterval {
    last: Option<HostInstant>,
    suppressed: u32,
}
impl ReportInterval {
    /// Returns the number of buffers suppressed since the previous report
    /// when this one may be made.
    fn admit(&mut self, now: HostInstant) -> Option<u32> {
        if self
            .last
            .is_some_and(|last| now.duration_since(last) < REPORT_INTERVAL)
        {
            self.suppressed += 1;
            return None;
        }
        self.last = Some(now);
        Some(std::mem::take(&mut self.suppressed))
    }
}

/// One channel's buffer timing, kept with the channel on the GPU thread.
#[derive(Default)]
pub(super) struct FrontEndTiming {
    buffers: u64,
    methods_timed_until: Option<HostInstant>,
    timing_methods: bool,
    slowest: Option<SlowMethod>,
    /// Work and waits of the parts of a parked buffer that ran.
    parked: Option<(Duration, Duration)>,
    slow_reports: ReportInterval,
    blocked_reports: ReportInterval,
}
impl FrontEndTiming {
    /// Starts a buffer, or resumes a parked one: its methods are timed while
    /// the timing window is open.
    #[inline]
    pub(super) fn begin_buffer(&mut self, start: Mark) {
        self.timing_methods = self
            .methods_timed_until
            .is_some_and(|until| start.at < until);
    }
    /// Ends the part of a buffer that ran before a wait parked it.
    #[cold]
    pub(super) fn park_buffer(&mut self, start: Mark, end: Mark) {
        let (work, waited) = end.since(start);
        let parked = self.parked.get_or_insert_default();
        parked.0 += work;
        parked.1 += waited;
    }
    /// The start of a method, when the buffer's methods are timed.
    #[inline]
    pub(super) fn method_start(&self) -> Option<Mark> {
        self.timing_methods.then(Mark::now)
    }
    /// Records a timed method that ended at `end`.
    #[cold]
    #[inline(never)]
    pub(super) fn method_end(&mut self, start: Mark, end: Mark, method: MethodContext) {
        let (work, _) = end.since(start);
        if self.slowest.is_none_or(|slowest| work > slowest.work) {
            self.slowest = Some(SlowMethod { method, work });
        }
    }
    /// Ends a buffer and returns its report when it is slow or blocked and
    /// the report is not suppressed. `queued_behind` counts the runnable
    /// buffers of other channels; it runs only for such a buffer.
    /// `time_methods` says whether a buffer at the trip opens the method
    /// timing window; it runs only for such a buffer.
    #[inline]
    pub(super) fn end_buffer(
        &mut self,
        start: Mark,
        end: Mark,
        queued_behind: impl FnOnce() -> usize,
        time_methods: impl FnOnce() -> bool,
    ) -> Option<Report> {
        self.buffers += 1;
        let wall = end.at.as_nanos().saturating_sub(start.at.as_nanos());
        if wall < SHORT_BUFFER_NANOS && self.parked.is_none() {
            self.slowest = None;
            return None;
        }
        self.end_long_buffer(start, end, queued_behind, time_methods)
    }
    #[cold]
    #[inline(never)]
    fn end_long_buffer(
        &mut self,
        start: Mark,
        end: Mark,
        queued_behind: impl FnOnce() -> usize,
        time_methods: impl FnOnce() -> bool,
    ) -> Option<Report> {
        let (mut work, mut waited) = end.since(start);
        if let Some((parked_work, parked_waits)) = self.parked.take() {
            work += parked_work;
            waited += parked_waits;
        }
        if work < METHOD_TIMING_TRIP && waited < BLOCKED_BUFFER {
            self.slowest = None;
            return None;
        }
        self.report(work, waited, end.at, queued_behind, time_methods)
    }
    fn report(
        &mut self,
        work: Duration,
        waited: Duration,
        end: HostInstant,
        queued_behind: impl FnOnce() -> usize,
        time_methods: impl FnOnce() -> bool,
    ) -> Option<Report> {
        let slowest = self.slowest.take();
        if work >= METHOD_TIMING_TRIP && time_methods() {
            self.methods_timed_until = end.checked_add(METHOD_TIMING_WINDOW);
        }
        if work >= SLOW_BUFFER {
            let suppressed = self.slow_reports.admit(end)?;
            return Some(Report::Slow(SlowBuffer {
                serial: self.buffers,
                work,
                waited,
                slowest,
                suppressed,
                queued_behind: queued_behind(),
            }));
        }
        if waited < BLOCKED_BUFFER {
            return None;
        }
        let queued_behind = queued_behind();
        if queued_behind == 0 {
            return None;
        }
        let suppressed = self.blocked_reports.admit(end)?;
        Some(Report::Blocked(BlockedBuffer {
            serial: self.buffers,
            waited,
            suppressed,
            queued_behind,
        }))
    }
}

impl Report {
    /// Logs the report for a buffer of `channel`.
    #[cold]
    #[inline(never)]
    pub(super) fn log(&self, channel: ChannelId) {
        match self {
            Self::Slow(buffer) => log::warn!(
                target: "Gpu",
                "Slow command buffer: channel {} buffer {} held the GPU front end for {:.1} ms of \
                 work, not counting {:.1} ms of waits; slowest method: {}; {} buffers of other \
                 channels queued behind it{}",
                channel.0,
                buffer.serial,
                milliseconds(buffer.work),
                milliseconds(buffer.waited),
                SlowestMethod(buffer.slowest),
                buffer.queued_behind,
                Suppressed("slow", buffer.suppressed),
            ),
            Self::Blocked(buffer) => log::warn!(
                target: "Gpu",
                "Blocked command buffer: channel {} buffer {} held the GPU front end for {:.1} ms \
                 of host waits (renderer replies, host syncs, counter results, queue \
                 backpressure); {} buffers of other channels queued behind it{}",
                channel.0,
                buffer.serial,
                milliseconds(buffer.waited),
                buffer.queued_behind,
                Suppressed("blocked", buffer.suppressed),
            ),
        }
    }
}

fn milliseconds(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

struct SlowestMethod(Option<SlowMethod>);
impl fmt::Display for SlowestMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Some(SlowMethod { method, work }) = self.0 else {
            return write!(
                f,
                "not timed (with Debug messages enabled, methods are timed for {} s after a \
                 buffer with {} ms of work)",
                METHOD_TIMING_WINDOW.as_secs(),
                METHOD_TIMING_TRIP.as_millis()
            );
        };
        match method {
            // Register byte offsets, as the class headers list methods.
            MethodContext {
                engine: Some(engine),
                method: Some(index),
                ..
            } => write!(f, "{} register {:#x}", engine_name(engine), index * 4)?,
            MethodContext {
                engine: Some(engine),
                macro_index: Some(index),
                ..
            } => write!(f, "{} macro {index}", engine_name(engine))?,
            MethodContext {
                engine: Some(engine),
                kind,
                words,
                ..
            } => write!(f, "{} {kind} ({words} words)", engine_name(engine))?,
            MethodContext { kind, .. } => f.write_str(kind)?,
        }
        write!(f, ", {:.1} ms of work", milliseconds(work))
    }
}

fn engine_name(engine: Engine) -> &'static str {
    match engine {
        Engine::Fifo => "FIFO",
        Engine::Threed => "3D",
        Engine::Compute => "compute",
        Engine::InlineToMemory => "inline-to-memory",
        Engine::Twod => "2D",
        Engine::Dma => "DMA",
    }
}

/// The number of reports of one kind suppressed since the previous one.
struct Suppressed(&'static str, u32);
impl fmt::Display for Suppressed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.1 {
            0 => Ok(()),
            count => write!(
                f,
                "; {count} more {} buffers on this channel since the previous report",
                self.0
            ),
        }
    }
}

#[cfg(test)]
mod tests;
