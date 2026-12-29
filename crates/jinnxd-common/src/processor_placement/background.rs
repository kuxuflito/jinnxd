//! Keeps background threads out of the way of the threads a frame waits on.
//!
//! Where the system declares processors those threads do not need, background
//! threads run on them alone, hardware threads of the same cores included, at
//! the normal priority. Elsewhere they run at a low priority, where the system
//! lets another thread undo it: work a frame comes to wait for must not stay
//! behind every other thread ([`BackgroundThreads::lift`]).

use super::{Processor, excluded_processors, host};
use std::collections::BTreeMap;

/// The physical cores the threads a frame waits on use at once: four guest
/// cores, the GPU's command, recording and submission threads, and a driver
/// thread. The scheduler keeps them in one cache group only if it has as many.
const FRAME_CORES: usize = 8;
/// The cores of a spare cache group left without a background thread, for the
/// frame's threads that the scheduler moves there and for other programs. The
/// process keeps the frame's threads off a slow island, which needs none.
const IDLE_SPARE_CORES: usize = 2;
/// The most background threads on spare cores.
const MAX_SPARE_THREADS: usize = 6;
/// The physical cores per background thread where no core is spare, and the
/// most threads there.
const CORES_PER_SHARED_THREAD: usize = 4;
const MAX_SHARED_THREADS: usize = 2;

/// How the process's background threads run.
#[derive(Debug)]
pub struct BackgroundThreads {
    placement: Placement,
    count: usize,
}
#[derive(Debug)]
enum Placement {
    /// On `spare` alone; a lifted thread runs on every processor of `allowed`.
    Spare {
        spare: Vec<Processor>,
        allowed: Vec<Processor>,
    },
    /// On every processor at a low priority; a lifted thread has `normal`, the one it started
    /// with.
    LowPriority { normal: host::ThreadPriority },
    /// As any other thread: the system would keep a lowered priority.
    Shared,
}

/// A background thread, for others to lift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackgroundThread(host::ThreadId);

impl BackgroundThreads {
    /// How background threads that the calling thread starts run on this
    /// system. The calling thread may run on every processor the process uses.
    pub fn of_system() -> Self {
        let declared = host::processors().unwrap_or_default();
        let allowed = host::allowed(&declared).unwrap_or_default();
        let island: Vec<Processor> = declared
            .into_iter()
            .filter(|processor| excluded_processors().contains(&processor.number))
            .collect();
        let (spare, idle) = if island.is_empty() {
            (spare_groups(&allowed), IDLE_SPARE_CORES)
        } else {
            (island, 0)
        };
        if !spare.is_empty() {
            return Self {
                count: core_count(&spare)
                    .saturating_sub(idle)
                    .clamp(1, MAX_SPARE_THREADS),
                placement: Placement::Spare { spare, allowed },
            };
        }
        Self {
            placement: host::permit_priority_restore().map_or(Placement::Shared, |normal| {
                Placement::LowPriority { normal }
            }),
            count: (core_count(&allowed) / CORES_PER_SHARED_THREAD).clamp(1, MAX_SHARED_THREADS),
        }
    }
    /// The number of background threads that leave the frame's threads their
    /// processors.
    pub fn count(&self) -> usize {
        self.count
    }
    /// The numbers of the processors background threads run on alone; empty
    /// where none are spare.
    pub fn spare_processors(&self) -> Vec<u32> {
        match &self.placement {
            Placement::Spare { spare, .. } => spare.iter().map(|spare| spare.number).collect(),
            Placement::LowPriority { .. } | Placement::Shared => Vec::new(),
        }
    }
    /// Makes the calling thread a background thread. A change the system refuses
    /// leaves it as it was.
    pub fn enter(&self) -> BackgroundThread {
        let thread = host::current_thread();
        match &self.placement {
            Placement::Spare { spare, .. } => {
                host::place_thread(thread, spare);
            }
            Placement::LowPriority { .. } => crate::thread_priority::lower_current_thread(),
            Placement::Shared => {}
        }
        BackgroundThread(thread)
    }
    /// Lets `thread`, which has not ended, run as the frame's threads do, until
    /// it calls [`Self::enter`] again.
    pub fn lift(&self, thread: BackgroundThread) {
        match &self.placement {
            Placement::Spare { allowed, .. } => {
                host::place_thread(thread.0, allowed);
            }
            Placement::LowPriority { normal } => host::restore_priority(thread.0, *normal),
            Placement::Shared => {}
        }
    }
}

fn core_count(processors: &[Processor]) -> usize {
    let mut cores: Vec<u32> = processors.iter().map(|processor| processor.core).collect();
    cores.sort_unstable();
    cores.dedup();
    cores.len()
}

/// The processors of every last-level cache group but the one the scheduler
/// fills first, when that group has a core for each of the frame's threads.
/// Empty when the declared speed and preference do not tell the groups apart:
/// the frame's threads may then be in any of them.
fn spare_groups(processors: &[Processor]) -> Vec<Processor> {
    let mut groups: BTreeMap<u32, Vec<Processor>> = BTreeMap::new();
    for processor in processors {
        groups.entry(processor.cache).or_default().push(*processor);
    }
    let order = |group: &[Processor]| {
        group
            .iter()
            .map(|processor| (processor.rank, processor.preference))
            .max()
    };
    let mut groups: Vec<Vec<Processor>> = groups.into_values().collect();
    groups.sort_by_key(|group| order(group));
    match (groups.pop(), groups.last()) {
        (Some(frame), Some(next))
            if order(&frame) > order(next) && core_count(&frame) >= FRAME_CORES =>
        {
            groups.concat()
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::{Processor, spare_groups};

    /// `cores` cores of two hardware threads each in cache group `cache`,
    /// numbered from `first` and preferred by `preference`.
    fn group(first: u32, cores: u32, cache: u32, preference: u32) -> Vec<Processor> {
        (first..first + cores)
            .flat_map(|core| [core, core + 16])
            .map(|number| Processor {
                id: number,
                number,
                cache,
                rank: 1024,
                core: number % 16,
                preference,
            })
            .collect()
    }

    #[test]
    fn spares_the_group_the_scheduler_fills_last() {
        let layout = [group(0, 8, 0, 186), group(8, 8, 8, 236)].concat();
        let mut spare: Vec<u32> = spare_groups(&layout)
            .iter()
            .map(|processor| processor.number)
            .collect();
        spare.sort_unstable();
        assert_eq!(
            spare,
            [0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23]
        );

        let undeclared = [group(0, 8, 0, 0), group(8, 8, 8, 0)].concat();
        assert!(spare_groups(&undeclared).is_empty());
        let too_small = [group(0, 8, 0, 186), group(8, 6, 8, 236)].concat();
        assert!(spare_groups(&too_small).is_empty());
        assert!(spare_groups(&group(0, 8, 0, 186)).is_empty());
    }
}
