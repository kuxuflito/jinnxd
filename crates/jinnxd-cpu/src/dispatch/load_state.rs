//! Disk-cache progress and the host's request to continue guest execution.
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicU8, AtomicU64, Ordering},
    },
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtcLoadingState {
    Start,
    Loading,
    Loaded,
    Precompiling,
    Precompiled,
}
const ENABLED: u8 = 0;
const CONTINUING: u8 = 1;
const CLOSING: u8 = 2;
const DISABLED: u8 = 3;
const JOURNALING: u8 = 4;
type Listener = dyn Fn(PtcLoadingState, usize, usize) + Send + Sync;
struct Inner {
    state: AtomicU8,
    next: AtomicU64,
    listeners: Mutex<BTreeMap<u64, Arc<Listener>>>,
}
/// The same process-owned state is retained by the CPU, persistence session and
/// host subscribers. Continue stops startup translation after each current unit.
#[derive(Clone)]
pub struct DiskCacheLoadState(Arc<Inner>);
pub struct LoadSubscription {
    owner: Weak<Inner>,
    id: u64,
}
impl Drop for LoadSubscription {
    fn drop(&mut self) {
        if let Some(owner) = self.owner.upgrade() {
            owner.listeners.lock().unwrap().remove(&self.id);
        }
    }
}
impl DiskCacheLoadState {
    pub(super) fn new() -> Self {
        Self(Arc::new(Inner {
            state: AtomicU8::new(DISABLED),
            next: AtomicU64::new(0),
            listeners: Mutex::default(),
        }))
    }
    pub fn subscribe(&self, listener: Arc<Listener>) -> LoadSubscription {
        let id = self.0.next.fetch_add(1, Ordering::Relaxed);
        self.0.listeners.lock().unwrap().insert(id, listener);
        LoadSubscription {
            owner: Arc::downgrade(&self.0),
            id,
        }
    }
    pub fn continue_execution(&self) {
        // Only a load still translating can continue; later states keep theirs.
        let _previous =
            self.0
                .state
                .compare_exchange(ENABLED, CONTINUING, Ordering::AcqRel, Ordering::Acquire);
    }
    pub(super) fn enable(&self) {
        self.0.state.store(ENABLED, Ordering::Release);
    }
    pub(super) fn translating(&self) -> bool {
        self.0.state.load(Ordering::Acquire) == ENABLED
    }
    pub(super) fn close(&self) {
        self.0.state.store(CLOSING, Ordering::Release);
    }
    pub(super) fn journaling(&self) {
        // A closing load keeps its state.
        let _previous = self
            .0
            .state
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |state| {
                matches!(state, ENABLED | CONTINUING).then_some(JOURNALING)
            });
    }
    pub(super) fn notify(&self, state: PtcLoadingState, current: usize, total: usize) {
        let listeners: Vec<_> = self.0.listeners.lock().unwrap().values().cloned().collect();
        for listener in listeners {
            listener(state, current, total);
        }
    }
}
