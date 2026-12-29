//! Least-recently-used textures without pool references.
//!
//! The cache only edits its lists and the textures' list keys. Reference
//! counting, flushes and removal from the texture cache happen in
//! `TextureCache`, which can call back into the cache.
use super::{TextureId, texture_arena::TextureArena};

const MIN_COUNT_FOR_DELETION: usize = 32;
/// The most textures the cache keeps.
pub(super) const MAX_CAPACITY: usize = 2048;
const GIB: u64 = 1024 * 1024 * 1024;
const MIN_TEXTURE_SIZE_CAPACITY: u64 = 512 * 1024 * 1024;
const DEFAULT_TEXTURE_SIZE_CAPACITY: u64 = GIB;
const MEMORY_SCALE_FACTOR: f32 = 0.50;

struct Node {
    texture: TextureId,
    size: u64,
    previous: Option<usize>,
    next: Option<usize>,
}

pub(crate) struct AutoDeleteCache {
    max_cache_memory_usage: u64,
    nodes: Vec<Option<Node>>,
    free: Vec<usize>,
    first: Option<usize>,
    last: Option<usize>,
    count: usize,
    total_size: u64,
}

impl Default for AutoDeleteCache {
    fn default() -> Self {
        Self {
            max_cache_memory_usage: DEFAULT_TEXTURE_SIZE_CAPACITY,
            nodes: Vec::new(),
            free: Vec::new(),
            first: None,
            last: None,
            count: 0,
            total_size: 0,
        }
    }
}

impl AutoDeleteCache {
    /// Sets the texture memory budget and returns it for logging.
    pub(crate) fn initialize(&mut self, cpu_memory_size: u64, maximum_gpu_memory: u64) -> u64 {
        let cpu_memory_size_gib = cpu_memory_size / GIB;
        let maximum_gpu_memory_gib = maximum_gpu_memory / GIB;
        let texture_size_capacity = cpu_memory_size.wrapping_sub(2 * GIB);
        let max_texture_size_capacity =
            if maximum_gpu_memory == 0 || cpu_memory_size_gib < 6 && maximum_gpu_memory_gib < 6 {
                DEFAULT_TEXTURE_SIZE_CAPACITY
            } else if cpu_memory_size_gib < 12 {
                texture_size_capacity
            } else {
                cpu_memory_size
            };
        let cache_memory = (maximum_gpu_memory as f32 * MEMORY_SCALE_FACTOR) as u64;
        self.max_cache_memory_usage = cache_memory.clamp(
            MIN_TEXTURE_SIZE_CAPACITY,
            max_texture_size_capacity.max(MIN_TEXTURE_SIZE_CAPACITY),
        );
        self.max_cache_memory_usage
    }

    fn over_budget(&self) -> bool {
        self.total_size > self.max_cache_memory_usage && self.count >= MIN_COUNT_FOR_DELETION
    }

    fn push_back(&mut self, texture: TextureId, size: u64) -> usize {
        let node = Node {
            texture,
            size,
            previous: self.last,
            next: None,
        };
        let key = match self.free.pop() {
            Some(key) => {
                self.nodes[key] = Some(node);
                key
            }
            None => {
                self.nodes.push(Some(node));
                self.nodes.len() - 1
            }
        };
        match self.last {
            Some(last) => self.nodes[last].as_mut().unwrap().next = Some(key),
            None => self.first = Some(key),
        }
        self.last = Some(key);
        self.count += 1;
        key
    }

    fn unlink(&mut self, key: usize) -> Node {
        let node = self.nodes[key].take().unwrap();
        match node.previous {
            Some(previous) => self.nodes[previous].as_mut().unwrap().next = node.next,
            None => self.first = node.next,
        }
        match node.next {
            Some(next) => self.nodes[next].as_mut().unwrap().previous = node.previous,
            None => self.last = node.previous,
        }
        self.free.push(key);
        self.count -= 1;
        node
    }

    /// Adds a texture the caller has given a reference. Returns the least
    /// used texture when the cache is over capacity, already unlinked; the
    /// caller flushes and releases it.
    pub(crate) fn add(
        &mut self,
        arena: &mut TextureArena,
        texture: TextureId,
    ) -> Option<TextureId> {
        let entry = arena.get_mut(texture)?;
        let size = entry.size();
        self.total_size += size;
        entry.cache_node = Some(self.push_back(texture, size));
        if self.count > MAX_CAPACITY || self.over_budget() {
            return self.remove_least_used(arena);
        }
        None
    }

    /// Moves a cached texture to the most recently used end. Returns the
    /// least used texture when the cache is over budget, as `add` does.
    pub(crate) fn lift(&mut self, arena: &mut TextureArena, key: usize) -> Option<TextureId> {
        if self.last != Some(key) {
            let node = self.unlink(key);
            let key = self.push_back(node.texture, node.size);
            if let Some(entry) = arena.get_mut(node.texture) {
                entry.cache_node = Some(key);
            }
        }
        if self.over_budget() {
            return self.remove_least_used(arena);
        }
        None
    }

    fn remove_least_used(&mut self, arena: &mut TextureArena) -> Option<TextureId> {
        let key = self.first?;
        let oldest = self.unlink(key);
        self.total_size -= oldest.size;
        if let Some(entry) = arena.get_mut(oldest.texture) {
            entry.cache_node = None;
        }
        Some(oldest.texture)
    }

    /// Unlinks a cached texture; false when it was not in the cache.
    pub(crate) fn remove(&mut self, arena: &mut TextureArena, texture: TextureId) -> bool {
        let Some(entry) = arena.get_mut(texture) else {
            return false;
        };
        let Some(key) = entry.cache_node.take() else {
            return false;
        };
        let node = self.unlink(key);
        self.total_size -= node.size;
        true
    }
}
