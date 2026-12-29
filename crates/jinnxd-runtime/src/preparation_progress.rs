use std::{
    sync::{
        OnceLock,
        atomic::{AtomicU64, Ordering},
    },
    time::Instant,
};

const NEVER: u64 = u64::MAX;

/// The process shares this timestamp across preparation passes.
pub(crate) struct ProgressGate {
    last: AtomicU64,
}
impl ProgressGate {
    pub(crate) const fn new() -> Self {
        Self {
            last: AtomicU64::new(NEVER),
        }
    }
    pub(crate) fn admit(&self, now: u64) -> bool {
        let last = self.last.load(Ordering::Relaxed);
        if last != NEVER && now.saturating_sub(last) < 1000 {
            return false;
        }
        self.last
            .compare_exchange(last, now, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok()
    }
}

static PROCESS_GATE: ProgressGate = ProgressGate::new();
pub(crate) fn process_gate() -> &'static ProgressGate {
    &PROCESS_GATE
}
pub(crate) fn monotonic_millis() -> u64 {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    ORIGIN
        .get_or_init(Instant::now)
        .elapsed()
        .as_millis()
        .min(u128::from(NEVER - 1)) as u64
}
