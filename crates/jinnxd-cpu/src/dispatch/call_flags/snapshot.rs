//! Snapshot ownership and the clearing of the proof.
use super::resolve::Sync;
use super::{Configuration, Coverage, Index, Proof, Snapshot};
use std::sync::atomic::Ordering;
fn sorted(values: &std::collections::HashSet<u64>) -> Vec<u64> {
    let mut values: Vec<_> = values.iter().copied().collect();
    values.sort_unstable();
    values
}
impl Proof {
    pub fn snapshot(&self) -> Option<Snapshot> {
        if !self.active() {
            return None;
        }
        let mut result = Snapshot::default();
        let sync = self.sync.lock().unwrap();
        result.sync_calls = sorted(&sync.calls);
        result.sync_returns = sorted(&sync.returns);
        result.reading_calls = sorted(&sync.reading_calls);
        result.sync_region = sorted(&sync.region);
        result.assumed_dead = sync.assumed.clone();
        drop(sync);
        result.coverage = self.coverage.lock().unwrap().ranges.clone();
        let index = self.index.lock().unwrap();
        result.arrivals = index
            .arrivals
            .iter()
            .chain(&index.arrivals_added)
            .copied()
            .collect();
        result.stale_branches = index
            .branches
            .iter()
            .chain(&index.branches_added)
            .copied()
            .collect();
        drop(index);
        result.arrivals.sort_unstable();
        result.arrivals.dedup();
        result.stale_branches.sort_unstable();
        result.stale_branches.dedup();
        result.stale_pages = self
            .stale
            .lock()
            .unwrap()
            .iter()
            .map(|(&page, &bits)| (page, bits))
            .collect();
        result.stale_pages.sort_by_key(|&(page, _)| page);
        result.stale_indirect = self
            .stale_indirect
            .lock()
            .unwrap()
            .iter()
            .map(|(&pc, &is_ip)| (pc, is_ip))
            .collect();
        result.stale_indirect.sort_unstable();
        Some(result)
    }
    /// Restore is only for the first process before native execution. A later
    /// process must merge a new startup sweep into this session's active proof.
    pub fn restore(&self, snapshot: Snapshot) {
        if self.configuration() != Configuration::Proven {
            return;
        }
        *self.sync.lock().unwrap() = Sync {
            calls: snapshot.sync_calls.into_iter().collect(),
            returns: snapshot.sync_returns.into_iter().collect(),
            reading_calls: snapshot.reading_calls.into_iter().collect(),
            region: snapshot.sync_region.into_iter().collect(),
            assumed: snapshot.assumed_dead,
        };
        self.coverage.lock().unwrap().ranges = snapshot.coverage;
        let mut arrivals = snapshot.arrivals;
        arrivals.sort_unstable();
        let mut branches = snapshot.stale_branches;
        branches.sort_by_key(|branch| branch.0);
        *self.index.lock().unwrap() = Index {
            arrivals,
            branches,
            ..Default::default()
        };
        *self.stale.lock().unwrap() = snapshot.stale_pages.into_iter().collect();
        *self.stale_indirect.lock().unwrap() = snapshot.stale_indirect.into_iter().collect();
        self.ever_armed.store(1, Ordering::Release);
        self.state.store(1, Ordering::Release);
    }
    /// Forgets everything known about a title's code, while no guest of it can execute. Each lock
    /// is taken separately.
    pub(crate) fn clear(&self) {
        self.violations.lock().unwrap().clear();
        self.stale_indirect.lock().unwrap().clear();
        self.address_taken.lock().unwrap().clear();
        self.state.store(0, Ordering::Release);
        self.ever_armed.store(0, Ordering::Release);
        *self.coverage.lock().unwrap() = Coverage::default();
        self.text.lock().unwrap().clear();
        *self.sync.lock().unwrap() = Sync::default();
        self.stale.lock().unwrap().clear();
        *self.index.lock().unwrap() = Index::default();
    }
}
