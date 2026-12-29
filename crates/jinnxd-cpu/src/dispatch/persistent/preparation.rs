//! Explicit precompilation shares the store's index and bounded append batch.
use super::{Store, unit_record};
use crate::dispatch::provider::{CompilationTier, TranslationRequest};
use std::sync::Arc;

pub(in crate::dispatch) struct PreparationStore {
    store: Arc<Store>,
    written_start: u64,
    dropped_start: u64,
}
impl PreparationStore {
    pub(in crate::dispatch) fn new(store: Arc<Store>) -> Self {
        store.flush_when_full();
        let (written_start, dropped_start) = store.preparation_counts();
        Self {
            store,
            written_start,
            dropped_start,
        }
    }
    pub(in crate::dispatch) fn stopped(&self) -> bool {
        self.store.stopped()
    }
    pub(in crate::dispatch) fn before_unit(&self) {
        // The store records flush failure; the claimed unit finishes before claims stop.
        drop(self.store.flush_above_half_limit());
    }
    pub(in crate::dispatch) fn append(&self, request: &TranslationRequest, artifact: &[u8]) {
        if super::super::call_flags::session().persistence_allowed() {
            self.store
                .try_append(unit_record(request, CompilationTier::Optimized, artifact));
        }
    }
    pub(in crate::dispatch) fn finish(self, stopped: bool) -> PreparationOutcome {
        self.store
            .finish_preparation(self.written_start, self.dropped_start, stopped)
    }
}

pub(in crate::dispatch) struct PreparationOutcome {
    pub(in crate::dispatch) stopped: bool,
    pub(in crate::dispatch) write_failed: bool,
    pub(in crate::dispatch) compacted: bool,
    pub(in crate::dispatch) dictionary: bool,
    pub(in crate::dispatch) written: usize,
    pub(in crate::dispatch) dropped: usize,
}
