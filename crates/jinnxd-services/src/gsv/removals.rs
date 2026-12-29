//! Page-table removals of the kernel-user worker, which wait for the GPU
//! work admitted before them.
//!
//! An unmap, a memory or region destruction and a sparse map request remove
//! or replace access to pages that queued GPU work may still reach. Each
//! such request becomes a removal: its actions, the fences of the channels
//! bound to the affected spaces, and its job event. Removals apply in
//! request order, each once its fences are reached, and then signal their
//! event. Work admitted before a request runs against the mappings it was
//! submitted with, later work runs after the change, and the guest reuses
//! the memory only after the event.
//!
//! Syncpoint callbacks run on the GPU threads, some under the counter
//! ordering lock, while those threads take the report and cache locks an
//! unmap takes in the other order. The callbacks therefore only count the
//! fences down and wake the removal thread, and the actions run there, or on
//! the request's own thread when its fences are already reached.
use super::gpu::GpuClient;
use crate::nv::Fence;
use jinnxd_gpu::{MappingKind, SyncpointWaiter};
use jinnxd_ipc::ServiceFault;
use jinnxd_kernel::WritableEvent;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    thread::JoinHandle,
};

/// A page-table or memory change a removal makes. GPU ranges are in one
/// server address space and end exclusive.
#[derive(Clone, Copy)]
pub(super) enum Action {
    /// Unmaps the range; pages inside a sparse reservation become sparse.
    Unmap { space: u32, start: u64, end: u64 },
    /// Maps the memory at `cpu` over the range: a GPU-only region's own
    /// remote memory back over a removed tile, or the memory a sparse map
    /// request points an already mapped tile at.
    Map {
        space: u32,
        start: u64,
        end: u64,
        cpu: u64,
        kind: MappingKind,
    },
    /// Ends the sparse reservation that is exactly the range.
    Release { space: u32, start: u64, end: u64 },
    /// Frees the remote memory of a destroyed GPU-only region.
    FreeRemote { cpu: u64, size: u64 },
}

impl Action {
    /// The GPU range the action changes in `space`, if any.
    fn range_in(self, space: u32) -> Option<(u64, u64)> {
        match self {
            Self::Unmap {
                space: own,
                start,
                end,
            }
            | Self::Map {
                space: own,
                start,
                end,
                ..
            }
            | Self::Release {
                space: own,
                start,
                end,
            } if own == space => Some((start, end)),
            _ => None,
        }
    }

    /// The action limited to `start..end` of its range, which it covers.
    fn within(self, start: u64, end: u64) -> Self {
        match self {
            Self::Unmap { space, .. } => Self::Unmap { space, start, end },
            Self::Map {
                space,
                start: from,
                cpu,
                kind,
                ..
            } => Self::Map {
                space,
                start,
                end,
                cpu: cpu + (start - from),
                kind,
            },
            other => other,
        }
    }

    pub(super) fn apply(self, client: &GpuClient) -> Result<(), ServiceFault> {
        let nv = &client.nv;
        let owner = client.process.id;
        match self {
            Self::Unmap { space, start, end } => {
                nv.unmap_server_space(owner, space, start, end - start)
            }
            Self::Map {
                space,
                start,
                end,
                cpu,
                kind,
            } => nv.map_server_space(owner, space, start, cpu, end - start, kind),
            Self::Release { space, start, end } => {
                nv.release_server_space(owner, space, start, end - start)
            }
            Self::FreeRemote { cpu, size } => client
                .process
                .memory
                .free_remote(cpu, size)
                .map_err(|error| ServiceFault::Native(Box::new(error))),
        }
    }
}

/// Whether an action of `actions` changes part of `start..end` of `space`.
pub(super) fn overlaps(actions: &[Action], space: u32, start: u64, end: u64) -> bool {
    actions.iter().any(|action| {
        action
            .range_in(space)
            .is_some_and(|(from, to)| from < end && start < to)
    })
}

/// Makes `start..end` of `space` free for a request that maps or reserves
/// it at once. An unmap or release over the range applies now, and a map
/// over it is dropped, since the request replaces those pages; the parts of
/// the actions outside the range stay.
fn take_over(
    client: &GpuClient,
    actions: &mut Vec<Action>,
    space: u32,
    start: u64,
    end: u64,
) -> Result<(), ServiceFault> {
    let mut index = 0;
    while index < actions.len() {
        let action = actions[index];
        let Some((from, to)) = action
            .range_in(space)
            .filter(|&(from, to)| from < end && start < to)
        else {
            index += 1;
            continue;
        };
        actions.remove(index);
        if let Action::Release { .. } = action {
            action.apply(client)?;
            continue;
        }
        // The parts outside the range stay queued even if the part inside
        // fails.
        for (piece_start, piece_end) in [(from, start.max(from)), (end.min(to), to)] {
            if piece_start < piece_end {
                actions.insert(index, action.within(piece_start, piece_end));
                index += 1;
            }
        }
        if !matches!(action, Action::Map { .. }) {
            action.within(from.max(start), to.min(end)).apply(client)?;
        }
    }
    Ok(())
}

/// The removals of one worker, in request order.
pub(super) struct Removals {
    shared: Arc<Shared>,
    /// Started at the first removal whose fences are not reached at once.
    thread: Mutex<Option<JoinHandle<()>>>,
}

struct Shared {
    client: Arc<GpuClient>,
    /// Held while a removal applies, so requests that take over a range
    /// see each removal either whole or applied.
    queue: Mutex<VecDeque<Removal>>,
    wake: Arc<Wake>,
    /// The first error a removal met after its request replied; the next
    /// request returns it.
    failure: Mutex<Option<ServiceFault>>,
}

struct Removal {
    actions: Vec<Action>,
    /// Fences not yet reached.
    remaining: Arc<AtomicUsize>,
    /// Dropping them with the removal unregisters their callbacks.
    _waiters: Vec<SyncpointWaiter>,
    event: WritableEvent,
}

/// What the removal thread waits on. Syncpoint callbacks take only this
/// lock, never one an action takes.
#[derive(Default)]
struct Wake {
    state: Mutex<WakeState>,
    changed: Condvar,
}

#[derive(Default)]
struct WakeState {
    /// Advances when a removal's last fence is reached.
    generation: u64,
    closed: bool,
}

impl Wake {
    fn advance(&self) {
        self.state.lock().unwrap().generation += 1;
        self.changed.notify_one();
    }
}

impl Removals {
    pub(super) fn new(client: Arc<GpuClient>) -> Self {
        Self {
            shared: Arc::new(Shared {
                client,
                queue: Mutex::default(),
                wake: Arc::default(),
                failure: Mutex::default(),
            }),
            thread: Mutex::default(),
        }
    }

    /// Returns the error a removal met since the last request.
    pub(super) fn take_failure(&self) -> Result<(), ServiceFault> {
        self.shared
            .failure
            .lock()
            .unwrap()
            .take()
            .map_or(Ok(()), Err)
    }

    /// Clears `event`, queues `actions` behind the earlier removals and
    /// applies them, then signals `event`, once every fence is reached.
    pub(super) fn push(
        &self,
        actions: Vec<Action>,
        fences: &[Fence],
        event: WritableEvent,
    ) -> Result<(), ServiceFault> {
        event.clear();
        let remaining = Arc::new(AtomicUsize::new(fences.len()));
        let syncpoints = self.shared.client.nv.runtime().syncpoints();
        let mut waiters = Vec::with_capacity(fences.len());
        for fence in fences {
            let remaining = remaining.clone();
            let wake = self.shared.wake.clone();
            let waiter = syncpoints
                .register(fence.syncpoint, fence.threshold, move || {
                    if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        wake.advance();
                    }
                })
                .map_err(|error| ServiceFault::Native(Box::new(error)))?;
            waiters.extend(waiter);
        }
        let waits = remaining.load(Ordering::Acquire) != 0;
        self.shared.queue.lock().unwrap().push_back(Removal {
            actions,
            remaining,
            _waiters: waiters,
            event,
        });
        if waits {
            self.start_thread()?;
        }
        self.shared.drain()
    }

    /// Takes `start..end` of `space` over from the queued removals, as
    /// [`take_over`] does for one list of actions.
    pub(super) fn take_over(&self, space: u32, start: u64, end: u64) -> Result<(), ServiceFault> {
        let client = &self.shared.client;
        let mut queue = self.shared.queue.lock().unwrap();
        for removal in queue.iter_mut() {
            take_over(client, &mut removal.actions, space, start, end)?;
        }
        Ok(())
    }

    /// Whether a queued removal changes part of `start..end` of `space`.
    pub(super) fn covers(&self, space: u32, start: u64, end: u64) -> bool {
        let queue = self.shared.queue.lock().unwrap();
        queue
            .iter()
            .any(|removal| overlaps(&removal.actions, space, start, end))
    }

    fn start_thread(&self) -> Result<(), ServiceFault> {
        let mut thread = self.thread.lock().unwrap();
        if thread.is_some() {
            return Ok(());
        }
        let shared = self.shared.clone();
        let handle = std::thread::Builder::new()
            .name("gsv-kuser-removals".into())
            .spawn(move || shared.run())
            .map_err(|error| ServiceFault::Native(Box::new(error)))?;
        *thread = Some(handle);
        Ok(())
    }
}

impl Shared {
    /// Applies the removals at the front whose fences are reached and
    /// signals their events. A failed action does not stop its removal: a
    /// retry cannot succeed, and a removal left queued or unsignalled would
    /// hold the guest and every later removal. The other actions still
    /// apply, the event signals, and the first error is returned; later
    /// ones are logged.
    fn drain(&self) -> Result<(), ServiceFault> {
        let mut queue = self.queue.lock().unwrap();
        let mut result = Ok(());
        while queue
            .front()
            .is_some_and(|removal| removal.remaining.load(Ordering::Acquire) == 0)
        {
            let removal = queue.pop_front().unwrap();
            for action in removal.actions {
                let Err(error) = action.apply(&self.client) else {
                    continue;
                };
                if result.is_ok() {
                    result = Err(error);
                } else {
                    log::error!(target: "ServiceGsv", "GPU memory removal failed: {error:?}");
                }
            }
            removal.event.signal();
        }
        result
    }

    /// The removal thread: drains whenever a removal's fences are reached,
    /// until the worker drops.
    fn run(&self) {
        loop {
            let seen = {
                let state = self.wake.state.lock().unwrap();
                if state.closed {
                    return;
                }
                state.generation
            };
            if let Err(error) = self.drain() {
                log::error!(target: "ServiceGsv", "GPU memory removal failed: {error:?}");
                self.failure.lock().unwrap().get_or_insert(error);
            }
            let mut state = self.wake.state.lock().unwrap();
            while state.generation == seen && !state.closed {
                state = self.wake.changed.wait(state).unwrap();
            }
        }
    }
}

impl Drop for Removals {
    /// Stops the removal thread. Removals still waiting are dropped with
    /// their waiters, so their jobs never signal.
    fn drop(&mut self) {
        self.shared.wake.state.lock().unwrap().closed = true;
        self.shared.wake.changed.notify_one();
        if let Some(thread) = self.thread.get_mut().unwrap().take()
            && thread.join().is_err()
        {
            log::error!(target: "ServiceGsv", "the GPU memory removal thread panicked");
        }
    }
}
