//! Owner-only views of shared tracking handles.
use super::{MultiRegionHandle, RegionHandle, UntrackedMemory, adaptive::Shadow};
use std::sync::Arc;

/// A region's adaptive comparison state, borrowed mutably by its synchronizing owner.
pub struct RegionQuery {
    pub(super) handle: RegionHandle,
    pub(super) memory: Arc<dyn UntrackedMemory>,
    pub(super) shadow: Shadow,
}

/// A multi-region handle's sequence and adaptive comparison state.
pub struct MultiRegionQuery {
    pub(super) handle: Arc<MultiRegionHandle>,
    pub(super) memory: Arc<dyn UntrackedMemory>,
    pub(super) shadows: Box<[Shadow]>,
    pub(super) number: i32,
    pub(super) clean: Box<[u64]>,
}

impl RegionQuery {
    pub fn handle(&self) -> &RegionHandle {
        &self.handle
    }
}

impl MultiRegionQuery {
    /// The query state of `handle` over `memory`, with every handle's copy still to take.
    pub(super) fn with_memory(
        handle: Arc<MultiRegionHandle>,
        memory: Arc<dyn UntrackedMemory>,
    ) -> Self {
        let count = handle.handles().len();
        Self {
            shadows: (0..count).map(|_| Shadow::new()).collect(),
            clean: vec![0; count.div_ceil(64)].into(),
            number: 0,
            handle,
            memory,
        }
    }
    pub fn handle(&self) -> &Arc<MultiRegionHandle> {
        &self.handle
    }
}
