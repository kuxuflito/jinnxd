use super::CpuEngine;
use std::{
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::Instant,
};

/// Translation work observed at the resolver and compiler boundaries.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CpuCacheActivity {
    pub restored: u64,
    pub stale: u64,
    pub demand_misses: u64,
    pub demand_compiles: u64,
    pub demand_acquisition_ns: u64,
    pub startup_compiles: u64,
    pub lookahead_compiles: u64,
    pub tier_promotions: u64,
}

#[derive(Default)]
pub(super) struct Counters {
    restored: AtomicU64,
    stale: AtomicU64,
    demand_misses: AtomicU64,
    pub(super) demand_compiles: AtomicU64,
    demand_acquisition_ns: AtomicU64,
    pub(super) startup_compiles: AtomicU64,
    pub(super) lookahead_compiles: AtomicU64,
    pub(super) tier_promotions: AtomicU64,
}

impl Counters {
    pub(super) fn record_store(&self, store: &super::super::persistent::Store) {
        let (installed, stale) = store.restore_counts();
        self.restored.fetch_add(installed, Relaxed);
        self.stale.fetch_add(stale, Relaxed);
    }

    pub(super) fn begin_miss(&self) -> DemandMiss<'_> {
        self.demand_misses.fetch_add(1, Relaxed);
        DemandMiss {
            started: Instant::now(),
            counters: self,
        }
    }

    fn snapshot(&self) -> CpuCacheActivity {
        CpuCacheActivity {
            restored: self.restored.load(Relaxed),
            stale: self.stale.load(Relaxed),
            demand_misses: self.demand_misses.load(Relaxed),
            demand_compiles: self.demand_compiles.load(Relaxed),
            demand_acquisition_ns: self.demand_acquisition_ns.load(Relaxed),
            startup_compiles: self.startup_compiles.load(Relaxed),
            lookahead_compiles: self.lookahead_compiles.load(Relaxed),
            tier_promotions: self.tier_promotions.load(Relaxed),
        }
    }
}

pub(super) struct DemandMiss<'a> {
    started: Instant,
    counters: &'a Counters,
}

impl Drop for DemandMiss<'_> {
    fn drop(&mut self) {
        let elapsed = u64::try_from(self.started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        self.counters
            .demand_acquisition_ns
            .fetch_add(elapsed, Relaxed);
    }
}

impl CpuEngine {
    /// Enables cache diagnostics before the guest and translation workers start.
    pub fn enable_cache_activity(&self) -> bool {
        if !matches!(
            *self.cache_info.lock().unwrap(),
            super::startup::CacheInfo::Registered { .. }
        ) {
            return false;
        }
        self.shared.cache_activity.get_or_init(Counters::default);
        true
    }

    /// Reads the counters after the guest and translation workers have stopped.
    pub fn cache_activity(&self) -> Option<CpuCacheActivity> {
        self.shared.cache_activity.get().map(Counters::snapshot)
    }
}
