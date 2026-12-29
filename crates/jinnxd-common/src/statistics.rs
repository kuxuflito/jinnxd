//! The game's frame cadence and the share of time the threads that process
//! the guest's GPU command lists (FIFO) spend busy. The threads that do the
//! work record into atomics without locks; a reader takes the figures over
//! a window of its own choosing.
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

/// Set in a [`PerformanceStatistics::fifo`] word while its thread processes
/// commands.
const FIFO_BUSY: u64 = 1 << 63;

/// How many of the latest game frames' times the 1% low is taken over:
/// about 17 seconds at 60 FPS, so that 1% of them is about ten frames.
const FRAME_HISTORY: usize = 1024;

/// The 1% low is the frame rate of the frame time that 99% of the frames
/// in the history took no longer than.
const ONE_PERCENT_LOW_QUANTILE: f64 = 0.99;

/// A thread that processes the guest's GPU command lists. The two form a
/// pipeline, so the busier one limits it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FifoThread {
    /// `GPU.MainThread`: fetches and decodes the commands and runs macros.
    Main,
    /// `GPU.Back`: applies the engine work the commands make.
    Back,
}

/// Shared by the display, which records each game frame a buffer queue
/// queues or replaces and each native presentation the display queues, the
/// [`FifoThread`]s, which record their command processing, and a reader.
/// Times are nanoseconds after `epoch`.
pub struct PerformanceStatistics {
    epoch: Instant,
    /// Game frames recorded since the epoch.
    frames: AtomicU64,
    /// When the last game frame was recorded, plus one; 0 before the first.
    last_frame: AtomicU64,
    /// The time between each of the latest game frames and the one before
    /// it, at the frame's number modulo [`FRAME_HISTORY`]; 0 for the first
    /// frame, which has none.
    frame_times: [AtomicU64; FRAME_HISTORY],
    /// For each [`FifoThread`]: without [`FIFO_BUSY`], the time it spent
    /// processing commands; with it, the time it spent idle before its
    /// current batch began, so that its busy time at any moment is that
    /// moment minus this, and a batch in progress counts towards the window
    /// a reader takes during it. Only its thread writes the word.
    fifo: [AtomicU64; 2],
}
impl Default for PerformanceStatistics {
    fn default() -> Self {
        Self {
            epoch: Instant::now(),
            frames: AtomicU64::new(0),
            last_frame: AtomicU64::new(0),
            frame_times: std::array::from_fn(|_| AtomicU64::new(0)),
            fifo: [AtomicU64::new(0), AtomicU64::new(0)],
        }
    }
}
impl PerformanceStatistics {
    fn now(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX >> 1)
    }
    /// Records a game frame queued or replaced in a buffer queue, or a
    /// native presentation queued.
    pub fn record_game_frame(&self) {
        self.game_frame_at(self.now());
    }
    /// Records that `thread`, the caller, starts processing commands.
    pub fn record_fifo_start(&self, thread: FifoThread) {
        self.fifo_start_at(thread, self.now());
    }
    /// Records that `thread`, the caller, waits for commands again.
    pub fn record_fifo_end(&self, thread: FifoThread) {
        self.fifo_end_at(thread, self.now());
    }
    /// A window that starts now; each [`PerformanceWindow::advance`] ends it
    /// and starts the next. Its 1% low leaves out the frames before it.
    pub fn window(&self) -> PerformanceWindow {
        self.window_at(self.now())
    }
    fn game_frame_at(&self, now: u64) {
        let frame = self.frames.fetch_add(1, Ordering::Relaxed);
        let previous = self.last_frame.swap(now + 1, Ordering::Relaxed);
        if previous != 0 {
            self.frame_times[frame as usize % FRAME_HISTORY]
                .store(now.saturating_sub(previous - 1), Ordering::Relaxed);
        }
    }
    fn fifo_start_at(&self, thread: FifoThread, now: u64) {
        let fifo = &self.fifo[thread as usize];
        let busy = fifo.load(Ordering::Relaxed);
        if busy & FIFO_BUSY == 0 {
            fifo.store(FIFO_BUSY | now.saturating_sub(busy), Ordering::Relaxed);
        }
    }
    fn fifo_end_at(&self, thread: FifoThread, now: u64) {
        let fifo = &self.fifo[thread as usize];
        let idle = fifo.load(Ordering::Relaxed);
        if idle & FIFO_BUSY != 0 {
            fifo.store(now.saturating_sub(idle & !FIFO_BUSY), Ordering::Relaxed);
        }
    }
    /// The time each [`FifoThread`] spent processing commands up to `now`.
    fn fifo_busy_at(&self, now: u64) -> [u64; 2] {
        self.fifo.each_ref().map(|fifo| {
            let fifo = fifo.load(Ordering::Relaxed);
            if fifo & FIFO_BUSY == 0 {
                fifo
            } else {
                now.saturating_sub(fifo & !FIFO_BUSY)
            }
        })
    }
    fn window_at(&self, now: u64) -> PerformanceWindow {
        let frames = self.frames.load(Ordering::Relaxed);
        PerformanceWindow {
            start: now,
            frames,
            fifo_busy: self.fifo_busy_at(now),
            first_frame: frames,
            frame_times: Box::new([0; FRAME_HISTORY]),
        }
    }
    /// The 1% low over the frames from `first_frame` on, at most the latest
    /// [`FRAME_HISTORY`] of them up to `frames`, sorted in `scratch`.
    fn one_percent_low(
        &self,
        first_frame: u64,
        frames: u64,
        scratch: &mut [u64; FRAME_HISTORY],
    ) -> f64 {
        let count = frames.saturating_sub(first_frame).min(FRAME_HISTORY as u64);
        let mut times = 0;
        for frame in frames - count..frames {
            let time = self.frame_times[frame as usize % FRAME_HISTORY].load(Ordering::Relaxed);
            if time != 0 {
                scratch[times] = time;
                times += 1;
            }
        }
        if times == 0 {
            return 0.;
        }
        let rank = ((times as f64 * ONE_PERCENT_LOW_QUANTILE).ceil() as usize).clamp(1, times) - 1;
        let (_, &mut time, _) = scratch[..times].select_nth_unstable(rank);
        1e9 / time as f64
    }
}

/// The figures of one window of [`PerformanceStatistics`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Performance {
    /// Game frames per second.
    pub game_fps: f64,
    /// The 1% low in frames per second: the rate of the 99th-percentile
    /// time between game frames, over the latest frames since the window
    /// was created, at most about 17 seconds of them at 60 FPS; zero
    /// before two frames.
    pub one_percent_low: f64,
    /// The share of the window the busier [`FifoThread`] spent processing
    /// commands, from 0 to 100.
    pub fifo_percent: f64,
}

/// Where a reader's current window of [`PerformanceStatistics`] started,
/// with room to sort the frame times the 1% low is taken from.
#[derive(Clone, Debug)]
pub struct PerformanceWindow {
    start: u64,
    frames: u64,
    fifo_busy: [u64; 2],
    /// The frame count when the window was created: earlier frames take
    /// no part in the 1% low.
    first_frame: u64,
    frame_times: Box<[u64; FRAME_HISTORY]>,
}
impl PerformanceWindow {
    /// The figures since the window started; the next window starts now.
    pub fn advance(&mut self, statistics: &PerformanceStatistics) -> Performance {
        self.advance_at(statistics, statistics.now())
    }
    fn advance_at(&mut self, statistics: &PerformanceStatistics, now: u64) -> Performance {
        let frames = statistics.frames.load(Ordering::Relaxed);
        let fifo_busy = statistics.fifo_busy_at(now);
        let elapsed = now.saturating_sub(self.start);
        let window_frames = frames.saturating_sub(self.frames);
        let busy = (fifo_busy.iter().zip(self.fifo_busy))
            .map(|(next, previous)| next.saturating_sub(previous))
            .max()
            .unwrap_or(0);
        (self.start, self.frames, self.fifo_busy) = (now, frames, fifo_busy);
        if elapsed == 0 {
            return Performance::default();
        }
        let seconds = Duration::from_nanos(elapsed).as_secs_f64();
        Performance {
            game_fps: window_frames as f64 / seconds,
            one_percent_low: statistics.one_percent_low(
                self.first_frame,
                frames,
                &mut self.frame_times,
            ),
            fifo_percent: (busy as f64 / elapsed as f64 * 100.0).min(100.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const MS: u64 = 1_000_000;

    #[test]
    fn a_batch_in_progress_counts_in_each_window_it_spans() {
        let statistics = PerformanceStatistics::default();
        let mut window = statistics.window_at(0);
        for frame in [10, 30, 80, 100] {
            statistics.game_frame_at(frame * MS);
        }
        statistics.fifo_start_at(FifoThread::Main, 100 * MS);
        statistics.fifo_end_at(FifoThread::Main, 150 * MS);
        statistics.fifo_start_at(FifoThread::Main, 450 * MS);
        statistics.fifo_start_at(FifoThread::Back, 120 * MS);
        statistics.fifo_end_at(FifoThread::Back, 130 * MS);
        let first = window.advance_at(&statistics, 500 * MS);
        assert_eq!(first.game_fps, 8.0);
        // Frame times 20, 50 and 20 ms: the 99th percentile is 50 ms.
        assert_eq!(first.one_percent_low, 20.0);
        assert_eq!(first.fifo_percent, 20.0);
        // The batch that began at 450 ms ends at 700 ms: 200 ms of this
        // window, none of it counted twice, and the busier thread's share.
        statistics.fifo_end_at(FifoThread::Main, 700 * MS);
        statistics.fifo_start_at(FifoThread::Back, 600 * MS);
        statistics.fifo_end_at(FifoThread::Back, 650 * MS);
        statistics.game_frame_at(900 * MS);
        let second = window.advance_at(&statistics, 1000 * MS);
        assert_eq!(second.game_fps, 2.0);
        assert_eq!(second.one_percent_low, 1.25);
        assert_eq!(second.fifo_percent, 40.0);
    }
}
