//! Renderer quantum cadence.
//!
//! The renderer is paced by the host clock, not by output consumption: each
//! quantum is followed by a wait for a 5 ms grid. After a stall it renders the
//! missed quanta back to back, but when more than five would be queued for
//! playback it skips ahead so that three remain.

/// One renderer quantum: 240 frames at 48 kHz.
pub const QUANTUM_NS: i64 = 5_000_000;
const MAX_BUFFERED: i64 = 5;
const TARGET_BUFFERED: i64 = 3;

/// Times are monotonic nanoseconds from any fixed origin before `start`.
///
/// Each run takes a new pacer, so the playback estimate does not carry over a
/// restart. The recording's restart case gives the same deadlines with a new
/// pacer.
#[derive(Clone, Copy, Debug)]
pub struct QuantumPacer {
    last: i64,
    playback_ends: i64,
}

impl QuantumPacer {
    pub fn new(start: i64) -> Self {
        Self {
            last: start,
            playback_ends: 0,
        }
    }
    /// Called after each quantum (and once before the first). Returns the time
    /// the next quantum may start; it starts at once if `now` is past it.
    pub fn next_deadline(&mut self, now: i64) -> i64 {
        if now > self.playback_ends {
            self.playback_ends = now;
        }
        self.playback_ends += QUANTUM_NS;
        let behind = (now - self.last) / QUANTUM_NS;
        let buffered = (self.playback_ends - now) / QUANTUM_NS + behind;
        if buffered > MAX_BUFFERED {
            self.last += QUANTUM_NS * (buffered - TARGET_BUFFERED);
        }
        self.last += QUANTUM_NS;
        self.last
    }
}
