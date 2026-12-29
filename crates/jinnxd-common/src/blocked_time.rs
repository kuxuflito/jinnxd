//! Wall time the current thread spends blocked in deliberate waits.
//!
//! The GPU front end subtracts it from the time a command buffer or method
//! holds the thread, so slow-work diagnostics report work rather than waits.
//! The waits sit several crates below the front end (renderer replies, host
//! syncs, queue backpressure, counter result waits); a per-thread total
//! reaches it without threading a counter through each of those interfaces.
//! It is per thread, so it needs no synchronization.
use crate::host_time::HostInstant;
use std::{cell::Cell, time::Duration};

thread_local! {
    static BLOCKED_NANOSECONDS: Cell<u64> = const { Cell::new(0) };
}

/// Runs `wait` and adds its wall time to the thread's blocked time. Call it
/// after the checks that find a wait already satisfied, so a satisfied wait
/// costs no clock read.
pub fn while_blocked<T>(wait: impl FnOnce() -> T) -> T {
    let start = HostInstant::now();
    let result = wait();
    let elapsed = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
    BLOCKED_NANOSECONDS.with(|total| total.set(total.get().saturating_add(elapsed)));
    result
}

/// The thread's blocked time so far. Differences between two readings give
/// the blocked time between them.
#[inline]
pub fn total() -> Duration {
    Duration::from_nanos(BLOCKED_NANOSECONDS.with(Cell::get))
}
