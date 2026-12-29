//! The operating system's monotonic clock.

const NANOSECONDS_PER_SECOND: u64 = 1_000_000_000;

/// CLOCK_MONOTONIC in nanoseconds.
#[cfg(target_os = "linux")]
#[inline]
pub(super) fn now() -> u64 {
    let mut point = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: CLOCK_MONOTONIC is always supported and writes the one
    // initialized, writable timespec passed; it cannot fail with these
    // arguments.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut point) };
    (point.tv_sec as u64)
        .wrapping_mul(NANOSECONDS_PER_SECOND)
        .wrapping_add(point.tv_nsec as u64)
}

/// The performance counter in nanoseconds. Windows serves it in user mode
/// from the invariant TSC where the TSC is usable, so it stays the source.
#[cfg(windows)]
#[inline]
pub(super) fn now() -> u64 {
    use windows_sys::Win32::System::Performance::{
        QueryPerformanceCounter, QueryPerformanceFrequency,
    };
    static FREQUENCY: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let frequency = *FREQUENCY.get_or_init(|| {
        let mut value = 0;
        // SAFETY: QueryPerformanceFrequency writes one writable i64. It
        // cannot fail on supported Windows versions and is fixed at boot.
        unsafe { QueryPerformanceFrequency(&mut value) };
        value as u64
    });
    let mut ticks = 0;
    // SAFETY: QueryPerformanceCounter writes one writable i64 and cannot fail
    // on supported Windows versions.
    unsafe { QueryPerformanceCounter(&mut ticks) };
    let ticks = ticks as u64;
    // Split the conversion so the multiplication cannot overflow.
    ticks / frequency * NANOSECONDS_PER_SECOND
        + ticks % frequency * NANOSECONDS_PER_SECOND / frequency
}
