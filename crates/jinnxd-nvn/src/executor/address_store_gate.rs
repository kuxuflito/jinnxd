//! The gate that holds fence completions back until the executor retires address-table stores.
use std::sync::atomic::{AtomicU64, Ordering};

/// Gates fence completion publication until the executor retires GPU address-table stores and
/// arms `PROT_NONE` writeback tracking on written guest pages.
#[derive(Default)]
pub(crate) struct AddressStoreGate {
    required: AtomicU64,
    retired: AtomicU64,
    state: std::sync::Mutex<(u64, bool)>,
    cv: std::sync::Condvar,
}
impl AddressStoreGate {
    pub(crate) fn record_write(&self, sequence: u64) {
        self.required.fetch_max(sequence, Ordering::Release);
    }
    pub(super) fn needs_wait(&self, sequence: u64) -> bool {
        let required = self.required.load(Ordering::Acquire);
        required != 0 && self.retired.load(Ordering::Acquire) < sequence.min(required)
    }
    pub(super) fn wait_retired(&self, sequence: u64) {
        let target = sequence.min(self.required.load(Ordering::Acquire));
        if target == 0 || self.retired.load(Ordering::Acquire) >= target {
            return;
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !guard.1 && guard.0 < target {
            guard = self
                .cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
    pub(super) fn mark_retired(&self, retired: u64) {
        if self.retired.load(Ordering::Relaxed) >= retired {
            return;
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if retired > guard.0 {
            guard.0 = retired;
            self.retired.store(retired, Ordering::Release);
            self.cv.notify_all();
        }
    }
    pub(super) fn close(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.1 = true;
        self.cv.notify_all();
    }
}
