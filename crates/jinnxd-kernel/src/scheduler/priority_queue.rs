//! Per-core priority lists share an arena with one slot per registered thread.
//! Only registration grows storage. Moving or rotating threads updates indices.
use super::{PRIORITIES, SchedulerError, SchedulingThread};
use crate::{platform::MAX_CPU_CORES, thread::ThreadId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ListKind {
    Scheduled,
    Suggested,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Membership {
    kind: ListKind,
    priority: usize,
}
#[derive(Clone, Copy, Default)]
struct Link {
    membership: Option<Membership>,
    previous: Option<usize>,
    next: Option<usize>,
}
struct QueueThread {
    id: ThreadId,
    links: [Link; MAX_CPU_CORES],
    next_free: Option<usize>,
}
#[derive(Clone, Copy, Default)]
struct Ends {
    first: Option<usize>,
    last: Option<usize>,
}
struct Lists {
    queues: [Ends; PRIORITIES],
    priorities: u64,
}
impl Default for Lists {
    fn default() -> Self {
        Self {
            queues: [Ends::default(); PRIORITIES],
            priorities: 0,
        }
    }
}
impl Lists {
    /// Priorities in ascending order, each list from first to last.
    fn iter<'a>(
        &'a self,
        threads: &'a [QueueThread],
        core: usize,
    ) -> impl Iterator<Item = ThreadId> + 'a {
        let mut mask = self.priorities;
        let mut current = None;
        std::iter::from_fn(move || {
            loop {
                if let Some(index) = current {
                    let thread: &QueueThread = &threads[index];
                    current = thread.links[core].next;
                    return Some(thread.id);
                }
                if mask == 0 {
                    return None;
                }
                let priority = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                current = self.queues[priority].first;
            }
        })
    }
}
enum Position {
    Front,
    Back,
}
/// A scheduling record owns its arena index until unregister detaches every
/// link. Only then can the free list reuse the slot for another thread.
pub(super) struct PriorityQueue {
    scheduled: Box<[Lists]>,
    suggested: Box<[Lists]>,
    threads: Vec<QueueThread>,
    free: Option<usize>,
}
/// Priorities at or above `PRIORITIES` have no list; a negative priority is a
/// fault (`SchedulerError::PriorityIndex`).
fn list_priority(priority: i32) -> Result<Option<usize>, SchedulerError> {
    if priority >= PRIORITIES as i32 {
        return Ok(None);
    }
    usize::try_from(priority)
        .map(Some)
        .map_err(|_| SchedulerError::PriorityIndex(priority))
}
impl PriorityQueue {
    pub(super) fn new(cores: usize) -> Self {
        Self {
            scheduled: (0..cores).map(|_| Lists::default()).collect(),
            suggested: (0..cores).map(|_| Lists::default()).collect(),
            threads: Vec::new(),
            free: None,
        }
    }
    pub(super) fn register(&mut self, id: ThreadId) -> usize {
        let thread = QueueThread {
            id,
            links: [Link::default(); MAX_CPU_CORES],
            next_free: None,
        };
        if let Some(index) = self.free {
            self.free = self.threads[index].next_free;
            self.threads[index] = thread;
            index
        } else {
            let index = self.threads.len();
            self.threads.push(thread);
            index
        }
    }
    fn lists(&mut self, kind: ListKind) -> &mut [Lists] {
        match kind {
            ListKind::Scheduled => &mut self.scheduled,
            ListKind::Suggested => &mut self.suggested,
        }
    }
    fn attach(&mut self, membership: Membership, core: usize, index: usize, position: Position) {
        let ends = self.lists(membership.kind)[core].queues[membership.priority];
        let (previous, next) = match position {
            Position::Front => (None, ends.first),
            Position::Back => (ends.last, None),
        };
        self.threads[index].links[core] = Link {
            membership: Some(membership),
            previous,
            next,
        };
        if let Some(previous) = previous {
            self.threads[previous].links[core].next = Some(index);
        }
        if let Some(next) = next {
            self.threads[next].links[core].previous = Some(index);
        }
        let lists = &mut self.lists(membership.kind)[core];
        let ends = &mut lists.queues[membership.priority];
        if previous.is_none() {
            ends.first = Some(index);
        }
        if next.is_none() {
            ends.last = Some(index);
        }
        lists.priorities |= 1 << membership.priority;
    }
    fn detach(&mut self, core: usize, index: usize) {
        let Link {
            membership,
            previous,
            next,
        } = std::mem::take(&mut self.threads[index].links[core]);
        let Some(membership) = membership else { return };
        if let Some(previous) = previous {
            self.threads[previous].links[core].next = next;
        }
        if let Some(next) = next {
            self.threads[next].links[core].previous = previous;
        }
        let lists = &mut self.lists(membership.kind)[core];
        let ends = &mut lists.queues[membership.priority];
        if previous.is_none() {
            ends.first = next;
        }
        if next.is_none() {
            ends.last = previous;
        }
        if ends.first.is_none() {
            lists.priorities &= !(1 << membership.priority);
        }
    }
    fn add(
        &mut self,
        kind: ListKind,
        priority: i32,
        core: usize,
        index: usize,
        position: Position,
    ) -> Result<(), SchedulerError> {
        let Some(priority) = list_priority(priority)? else {
            return Ok(());
        };
        if self.threads[index].links[core].membership.is_some() {
            return Err(SchedulerError::QueueNode {
                thread: self.threads[index].id,
                core,
            });
        }
        self.attach(Membership { kind, priority }, core, index, position);
        Ok(())
    }
    fn take(
        &mut self,
        kind: ListKind,
        priority: i32,
        core: usize,
        index: usize,
    ) -> Result<(), SchedulerError> {
        let Some(priority) = list_priority(priority)? else {
            return Ok(());
        };
        if self.threads[index].links[core].membership != Some(Membership { kind, priority }) {
            return Err(SchedulerError::QueueNode {
                thread: self.threads[index].id,
                core,
            });
        }
        self.detach(core, index);
        Ok(())
    }
    pub(super) fn schedule(
        &mut self,
        priority: i32,
        core: usize,
        index: usize,
    ) -> Result<(), SchedulerError> {
        self.add(ListKind::Scheduled, priority, core, index, Position::Back)
    }
    pub(super) fn schedule_prepend(
        &mut self,
        priority: i32,
        core: usize,
        index: usize,
    ) -> Result<(), SchedulerError> {
        self.add(ListKind::Scheduled, priority, core, index, Position::Front)
    }
    pub(super) fn suggest(
        &mut self,
        priority: i32,
        core: usize,
        index: usize,
    ) -> Result<(), SchedulerError> {
        self.add(ListKind::Suggested, priority, core, index, Position::Front)
    }
    pub(super) fn unschedule(
        &mut self,
        priority: i32,
        core: usize,
        index: usize,
    ) -> Result<(), SchedulerError> {
        self.take(ListKind::Scheduled, priority, core, index)
    }
    pub(super) fn unsuggest(
        &mut self,
        priority: i32,
        core: usize,
        index: usize,
    ) -> Result<(), SchedulerError> {
        self.take(ListKind::Suggested, priority, core, index)
    }
    pub(super) fn unregister(&mut self, index: usize) {
        for core in 0..self.scheduled.len() {
            self.detach(core, index);
        }
        self.threads[index].next_free = self.free;
        self.free = Some(index);
    }
    /// Moves the thread to the end of its list and returns the list's first thread.
    pub(super) fn reschedule(
        &mut self,
        priority: usize,
        core: usize,
        index: usize,
    ) -> Option<ThreadId> {
        let membership = Membership {
            kind: ListKind::Scheduled,
            priority,
        };
        if self.threads[index].links[core].membership == Some(membership) {
            self.detach(core, index);
            self.attach(membership, core, index, Position::Back);
        }
        self.first_with_priority(core, priority)
    }
    /// Moves a thread to `destination`: scheduled there, suggested on its previous
    /// core. A thread outside the queue priorities changes only its active core.
    pub(super) fn transfer_to_core(&mut self, destination: i32, thread: &mut SchedulingThread) {
        let source = thread.active_core;
        if source == destination {
            return;
        }
        thread.active_core = destination;
        let Ok(Some(priority)) = list_priority(thread.dynamic_priority) else {
            return;
        };
        let index = thread.queue_slot;
        if let Ok(source) = usize::try_from(source) {
            self.detach(source, index);
        }
        if let Ok(destination) = usize::try_from(destination) {
            self.detach(destination, index);
            self.attach(
                Membership {
                    kind: ListKind::Scheduled,
                    priority,
                },
                destination,
                index,
                Position::Back,
            );
        }
        if let Ok(source) = usize::try_from(source) {
            self.attach(
                Membership {
                    kind: ListKind::Suggested,
                    priority,
                },
                source,
                index,
                Position::Front,
            );
        }
    }
    pub(super) fn scheduled_threads(&self, core: usize) -> impl Iterator<Item = ThreadId> + '_ {
        self.scheduled[core].iter(&self.threads, core)
    }
    pub(super) fn suggested_threads(&self, core: usize) -> impl Iterator<Item = ThreadId> + '_ {
        self.suggested[core].iter(&self.threads, core)
    }
    /// The first scheduled thread of the core's highest non-empty priority.
    pub(super) fn first(&self, core: usize) -> Option<ThreadId> {
        let mask = self.scheduled[core].priorities;
        if mask == 0 {
            None
        } else {
            self.first_with_priority(core, mask.trailing_zeros() as usize)
        }
    }
    pub(super) fn first_with_priority(&self, core: usize, priority: usize) -> Option<ThreadId> {
        self.scheduled[core].queues[priority]
            .first
            .map(|index| self.threads[index].id)
    }
}
