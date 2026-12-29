//! Runtime settings the caches of a process read.

const GIB: u64 = 1 << 30;

/// Configurable inputs of the caches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CacheBudgetSettings {
    /// Emulated DRAM size used to budget the texture auto-delete cache.
    pub emulated_memory_bytes: u64,
}
impl Default for CacheBudgetSettings {
    fn default() -> Self {
        Self {
            emulated_memory_bytes: 4 * GIB,
        }
    }
}
