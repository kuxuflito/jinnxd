//! Published translations, keyed by guest entry. Execution mode is a resolver input; dispatch
//! reads them without the engine's state lock.
use super::native_entry::EntryMetadata;
use super::provider::{CompilationTier, ExecutableTranslation, TranslationRequest};
use crate::guest::ExecutionMode;
use rustc_hash::FxHashMap;
use std::sync::{
    Arc, RwLock,
    atomic::{AtomicUsize, Ordering},
};

/// Identity of a translation. The captured bytes, the tier and the execution
/// bound are not part of it.
pub(super) type Key = (u64, ExecutionMode);

pub(super) fn mode_code(mode: ExecutionMode) -> u32 {
    match mode {
        ExecutionMode::A64 => 0,
        ExecutionMode::Arm => 1,
        ExecutionMode::Thumb => 2,
    }
}

pub(super) fn key_of(request: &TranslationRequest) -> Key {
    (request.entry, request.mode)
}

/// A published translation. Only its counters and flags change afterwards.
pub(super) struct Unit {
    pub request: TranslationRequest,
    pub code: Arc<dyn ExecutableTranslation>,
    pub tier: CompilationTier,
    pub metadata: Arc<EntryMetadata>,
}
impl Unit {
    pub fn new(
        request: TranslationRequest,
        code: Arc<dyn ExecutableTranslation>,
        tier: CompilationTier,
        speculative: bool,
        unprofiled: bool,
    ) -> Self {
        Self {
            request,
            code,
            tier,
            metadata: Arc::new(EntryMetadata::new(speculative, unprofiled)),
        }
    }
}

const SHARDS: usize = 64;

/// Padded so that readers of different shards do not share a cache line.
#[repr(align(128))]
#[derive(Default)]
struct Shard(RwLock<FxHashMap<u64, Arc<Unit>>>);

/// Readers take one shard's read lock. Writers must hold the engine's state
/// lock, which orders publication with the invalidation log, and must not take
/// that lock while holding a shard lock.
pub(super) struct UnitTable {
    shards: Box<[Shard]>,
    len: AtomicUsize,
}
impl UnitTable {
    pub fn new() -> Self {
        Self {
            shards: (0..SHARDS).map(|_| Shard::default()).collect(),
            len: AtomicUsize::new(0),
        }
    }
    fn shard(&self, key: &Key) -> &RwLock<FxHashMap<u64, Arc<Unit>>> {
        &self.shards[(key.0 >> 2) as usize % SHARDS].0
    }
    pub fn get(&self, key: &Key) -> Option<Arc<Unit>> {
        self.shard(key).read().unwrap().get(&key.0).cloned()
    }
    pub fn contains(&self, key: &Key) -> bool {
        self.shard(key).read().unwrap().contains_key(&key.0)
    }
    /// Whether `unit` is the translation currently published for its key.
    pub fn is_published(&self, unit: &Arc<Unit>) -> bool {
        let key = key_of(&unit.request);
        self.shard(&key)
            .read()
            .unwrap()
            .get(&key.0)
            .is_some_and(|published| Arc::ptr_eq(published, unit))
    }
    pub fn hits(&self, key: &Key) -> Option<u64> {
        self.shard(key).read().unwrap().get(&key.0).map(|unit| {
            unit.code
                .native_call_count()
                .map_or_else(|| unit.metadata.hits.load(Ordering::Relaxed), u64::from)
        })
    }
    pub fn len(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Publishes `unit` and returns the unit it replaced.
    pub fn insert(&self, unit: Arc<Unit>) -> Option<Arc<Unit>> {
        let key = key_of(&unit.request);
        let replaced = self.shard(&key).write().unwrap().insert(key.0, unit);
        if replaced.is_none() {
            self.len.fetch_add(1, Ordering::Relaxed);
        }
        replaced
    }
    pub fn remove(&self, key: &Key) -> Option<Arc<Unit>> {
        let removed = self.shard(key).write().unwrap().remove(&key.0);
        if removed.is_some() {
            self.len.fetch_sub(1, Ordering::Relaxed);
        }
        removed
    }
    /// Visits every unit, one shard read lock at a time.
    pub fn for_each(&self, mut visit: impl FnMut(&Arc<Unit>)) {
        for shard in &self.shards {
            shard.0.read().unwrap().values().for_each(&mut visit);
        }
    }
    pub fn drain(&self) -> Vec<Arc<Unit>> {
        let mut units = Vec::new();
        for shard in &self.shards {
            units.extend(shard.0.write().unwrap().drain().map(|(_, unit)| unit));
        }
        self.len.store(0, Ordering::Relaxed);
        units
    }
}
