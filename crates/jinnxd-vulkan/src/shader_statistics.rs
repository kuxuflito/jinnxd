//! Live shader-object creation counts, which host logging summarizes and
//! the status bar shows.
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};
static BINARY_COUNT: AtomicU64 = AtomicU64::new(0);
static BINARY_TICKS: AtomicU64 = AtomicU64::new(0);
static COMPILED_COUNT: AtomicU64 = AtomicU64::new(0);
static COMPILED_TICKS: AtomicU64 = AtomicU64::new(0);
/// Count one successful creation group, irrespective of stage count.
pub(crate) fn record(from_binary: bool, elapsed: Duration) {
    let ticks = (elapsed.as_nanos() / 100).min(u128::from(u64::MAX)) as u64;
    let total = if from_binary {
        BINARY_TICKS.fetch_add(ticks, Ordering::Relaxed);
        BINARY_COUNT
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1)
            .wrapping_add(COMPILED_COUNT.load(Ordering::Relaxed))
    } else {
        COMPILED_TICKS.fetch_add(ticks, Ordering::Relaxed);
        COMPILED_COUNT
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_add(1)
            .wrapping_add(BINARY_COUNT.load(Ordering::Relaxed))
    };
    if total.is_multiple_of(256) || (total < 256 && total.is_power_of_two()) {
        let binaries = BINARY_COUNT.load(Ordering::Relaxed);
        let compiled = COMPILED_COUNT.load(Ordering::Relaxed);
        log::info!(target:"Gpu","Shader objects: {binaries} from saved binaries ({:.2} ms each), {compiled} compiled ({:.2} ms each)",average(BINARY_TICKS.load(Ordering::Relaxed),binaries),average(COMPILED_TICKS.load(Ordering::Relaxed),compiled));
    }
}
/// Shader-object groups this process has compiled from source, not from
/// saved binaries, so far.
pub fn compiled_shader_objects() -> u64 {
    COMPILED_COUNT.load(Ordering::Relaxed)
}
fn average(ticks: u64, count: u64) -> f64 {
    if count == 0 {
        0.0
    } else {
        ticks as f64 / count as f64 / 10_000.0
    }
}
