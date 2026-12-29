//! File and cache operations for the frontend's game tools.
mod cache;
mod trim;

pub use crate::operations::xci::XciOutcome;
pub use cache::{CachePart, CacheSizes, cache_sizes, clear_cache};
pub use trim::{TrimAction, TrimInfo, TrimResult, TrimStatus, inspect, run};

#[cfg(test)]
mod tests;
