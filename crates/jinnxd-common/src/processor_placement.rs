//! Keeps the process off a slow processor island.
//!
//! Some processors pair their regular cores with a few low-power cores that
//! share no cache with the rest. The system scheduler places latency-critical
//! threads there for part of their run time, which slows every frame. At
//! start-up the process restricts itself to the processors outside such an
//! island, decided from the topology the system declares.
//!
//! Background threads take the processors the rest of the process leaves free
//! ([`background`]).

pub mod background;

use std::sync::OnceLock;

#[cfg(target_os = "linux")]
#[expect(unsafe_code, reason = "the process affinity calls")]
mod linux;
#[cfg(windows)]
#[expect(unsafe_code, reason = "the CPU set calls")]
mod windows;

#[cfg(target_os = "linux")]
use linux as host;
#[cfg(not(any(windows, target_os = "linux")))]
use unsupported as host;
#[cfg(windows)]
use windows as host;

/// One logical processor as the system declares it.
#[derive(Clone, Copy, Debug)]
struct Processor {
    /// The system's handle for the processor: the CPU number on Linux, the
    /// CPU set ID on Windows.
    id: u32,
    /// The processor number shown to the user.
    number: u32,
    /// Identifies the last-level cache the processor shares.
    cache: u32,
    /// The declared performance; higher is faster.
    rank: u32,
    /// Identifies the physical core the processor is a hardware thread of.
    core: u32,
    /// The order in which the system's scheduler fills equally fast cores,
    /// higher first; equal where the system declares none.
    preference: u32,
}

/// The processors left out by `avoid_slow_island`. Written once before any
/// other thread exists, read when the log starts.
static EXCLUDED: OnceLock<Vec<u32>> = OnceLock::new();

/// Restricts the process to the processors outside a slow island, within the
/// processors it may already use. Threads created later inherit the
/// restriction, so it must run before the process starts any thread.
pub fn avoid_slow_island() {
    let Some(processors) = host::processors() else {
        return;
    };
    let island = slow_island(&processors);
    if island.is_empty() {
        return;
    }
    let Some(allowed) = host::allowed(&processors) else {
        return;
    };
    let (excluded, kept): (Vec<Processor>, Vec<Processor>) = allowed
        .into_iter()
        .partition(|processor| island.contains(&processor.number));
    if excluded.is_empty() || kept.is_empty() || !host::restrict_to(&kept) {
        return;
    }
    EXCLUDED.get_or_init(|| excluded.iter().map(|processor| processor.number).collect());
}

/// The numbers of the processors `avoid_slow_island` left out; empty when it
/// changed nothing.
pub fn excluded_processors() -> &'static [u32] {
    EXCLUDED.get().map_or(&[], Vec::as_slice)
}

/// The numbers of the processors in slow islands: last-level cache groups
/// whose processors all have the lowest rank present while another group has
/// a faster processor. Empty when every group holds a faster processor or all
/// ranks are equal.
fn slow_island(processors: &[Processor]) -> Vec<u32> {
    let Some(lowest) = processors.iter().map(|processor| processor.rank).min() else {
        return Vec::new();
    };
    let fast_caches: Vec<u32> = processors
        .iter()
        .filter(|processor| processor.rank > lowest)
        .map(|processor| processor.cache)
        .collect();
    if fast_caches.is_empty() {
        return Vec::new();
    }
    processors
        .iter()
        .filter(|processor| !fast_caches.contains(&processor.cache))
        .map(|processor| processor.number)
        .collect()
}

/// Hosts without a topology query change nothing.
#[cfg(not(any(windows, target_os = "linux")))]
mod unsupported {
    use super::Processor;

    pub(super) fn processors() -> Option<Vec<Processor>> {
        None
    }

    pub(super) fn allowed(_processors: &[Processor]) -> Option<Vec<Processor>> {
        None
    }

    pub(super) fn restrict_to(_processors: &[Processor]) -> bool {
        false
    }

    pub(super) type ThreadId = ();

    pub(super) fn current_thread() -> ThreadId {}

    pub(super) fn place_thread(_thread: ThreadId, _processors: &[Processor]) -> bool {
        false
    }

    pub(super) type ThreadPriority = ();

    pub(super) fn permit_priority_restore() -> Option<ThreadPriority> {
        None
    }

    pub(super) fn restore_priority(_thread: ThreadId, _priority: ThreadPriority) {}
}

#[cfg(test)]
mod tests {
    use super::{Processor, slow_island};

    /// Processors numbered from zero, each as (cache, rank).
    fn processors(layout: &[(u32, u32)]) -> Vec<Processor> {
        layout
            .iter()
            .zip(0..)
            .map(|(&(cache, rank), number)| Processor {
                id: number,
                number,
                cache,
                rank,
                core: number,
                preference: 0,
            })
            .collect()
    }

    #[test]
    fn excludes_only_a_cache_group_of_lowest_rank_processors() {
        // Two faster cores and eight slower ones share an L3; four slower
        // cores share only their own L2.
        let mut layout = vec![(0, 1); 2];
        layout.extend([(0, 0); 8]);
        layout.extend([(10, 0); 4]);
        assert_eq!(slow_island(&processors(&layout)), [10, 11, 12, 13]);

        let one_cache = [(0, 1), (0, 1), (0, 0), (0, 0)];
        assert!(slow_island(&processors(&one_cache)).is_empty());

        let equal_ranks = [(0, 0), (0, 0), (8, 0), (8, 0)];
        assert!(slow_island(&processors(&equal_ranks)).is_empty());

        let mixed_groups = [(0, 1), (0, 0), (8, 1), (8, 0)];
        assert!(slow_island(&processors(&mixed_groups)).is_empty());
    }
}
