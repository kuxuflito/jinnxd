use crate::{Error, GpuQueues, Result, resources::Fence};
use jinnxd_common::host_time::HostInstant;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

/// A submission's fence and the queues of the channels whose work it holds.
pub(super) type ChannelFence = (Arc<Fence>, GpuQueues);
#[derive(Default)]
struct State {
    assigned: bool,
    pending: bool,
    /// The queues of the channels whose work the pending recording holds.
    pending_queues: GpuQueues,
    closed: bool,
    signaled: bool,
    fences: Vec<ChannelFence>,
}
/// When the recording that holds the work before a sync point is submitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncSubmission {
    /// Before the point is assigned: its waiters find the work on the host
    /// GPU.
    Immediate,
    /// With the recording's next submission, or when a waiter asks for it.
    Deferred,
    /// Behind a barrier that orders later commands after those before the
    /// point. The recording is submitted at the point if its queue has no
    /// unfinished submission. Otherwise it stays open as for `Deferred`,
    /// and no longer than until the render thread runs out of commands
    /// while that queue has no unfinished submission.
    DeferredInOrder,
    /// At the point if the recording holds the query copy of a counter
    /// report, whose value reaches guest memory only once the host GPU ran
    /// the copy. Otherwise the copies recorded before the point are already
    /// submitted; the recording stays open as for `Deferred`, and no longer
    /// than until the render thread runs out of commands while its queue
    /// has no unfinished submission.
    DeferredUnlessReports,
}
pub(super) struct SyncPoint {
    id: u64,
    /// Whether the render thread submits the recording the point is pending
    /// on before it sleeps with that recording's queue idle.
    submitted_when_idle: bool,
    state: Mutex<State>,
    changed: Condvar,
}
impl SyncPoint {
    pub(super) fn submitted_when_idle(&self) -> bool {
        self.submitted_when_idle
    }
    /// Assigns the fences of the submissions before the point; `pending`
    /// holds the queues of the channels whose work the open recording holds,
    /// if it holds any.
    pub(super) fn assign(&self, fences: Vec<ChannelFence>, pending: Option<GpuQueues>) {
        let mut state = self.state.lock().unwrap();
        state.fences = fences;
        state.pending = pending.is_some();
        state.pending_queues = pending.unwrap_or(GpuQueues::NONE);
        state.assigned = true;
        self.changed.notify_all();
    }
    pub(super) fn submitted(&self, fence: Arc<Fence>, queues: GpuQueues) {
        let mut state = self.state.lock().unwrap();
        let queues = queues | state.pending_queues;
        state.fences.push((fence, queues));
        state.pending = false;
        self.changed.notify_all();
    }
    fn ready(&self) -> Result<bool> {
        let mut state = self.state.lock().unwrap();
        if state.signaled {
            return Ok(true);
        }
        if !state.assigned || state.pending {
            return Ok(false);
        }
        for (fence, _) in &state.fences {
            if !fence.ready()? {
                return Ok(false);
            }
        }
        state.signaled = true;
        Ok(true)
    }
    /// Waits for the work before the point of the channels of `queues`,
    /// checking closure between bounded fence waits.
    fn wait(&self, queues: GpuQueues, wake_flush: impl FnOnce()) -> Result<()> {
        // A closed point takes the slow path, which reports it closed.
        let state = self.state.lock().unwrap();
        if state.signaled && !state.closed {
            return Ok(());
        }
        drop(state);
        jinnxd_common::blocked_time::while_blocked(|| self.block_until_signaled(queues, wake_flush))
    }
    fn block_until_signaled(&self, queues: GpuQueues, wake_flush: impl FnOnce()) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        while !state.assigned && !state.closed {
            state = self.changed.wait(state).unwrap();
        }
        if state.closed {
            return Err(Error::Unsupported("GAL sync closed"));
        }
        if state.signaled {
            return Ok(());
        }
        if state.pending && state.pending_queues.intersects(queues) {
            drop(state);
            wake_flush();
            state = self.state.lock().unwrap();
            while state.pending && !state.closed {
                state = self.changed.wait(state).unwrap();
            }
            if state.closed {
                return Err(Error::Unsupported("GAL sync closed"));
            }
        }
        let fences: Vec<_> = state
            .fences
            .iter()
            .filter(|(_, held)| held.intersects(queues))
            .map(|(fence, _)| fence.clone())
            .collect();
        // A wait for some channels' work, or for submitted work while the
        // open recording holds more, leaves the point unsignaled.
        let partial = state.pending || queues != GpuQueues::ALL;
        drop(state);
        for fence in fences {
            loop {
                if self.state.lock().unwrap().closed {
                    return Err(Error::Unsupported("GAL sync closed"));
                }
                if fence.wait_timeout(Duration::from_secs(1))? {
                    break;
                }
            }
        }
        let mut state = self.state.lock().unwrap();
        if state.closed {
            return Err(Error::Unsupported("GAL sync closed"));
        }
        if !partial {
            state.signaled = true;
        }
        Ok(())
    }
}
#[derive(Default)]
struct Handles {
    first: u64,
    list: VecDeque<Arc<SyncPoint>>,
    closed: bool,
}
#[derive(Default)]
pub(super) struct SyncManager {
    handles: Mutex<Handles>,
    flush_requested: AtomicBool,
    wait_ns: AtomicU64,
}
impl SyncManager {
    pub(super) fn create(&self, id: u64, submission: SyncSubmission) -> Result<Arc<SyncPoint>> {
        let mut handles = self.handles.lock().unwrap();
        if handles.closed {
            return Err(Error::Unsupported("GAL sync manager closed"));
        }
        let point = Arc::new(SyncPoint {
            id,
            submitted_when_idle: matches!(
                submission,
                SyncSubmission::DeferredInOrder | SyncSubmission::DeferredUnlessReports
            ),
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        });
        handles.list.push_back(point.clone());
        Ok(point)
    }
    pub(super) fn current(&self) -> Result<u64> {
        let handles = self.handles.lock().unwrap();
        let mut current = handles.first;
        for point in &handles.list {
            if point.id > current && point.ready()? {
                current = point.id;
            }
        }
        Ok(current)
    }
    pub(super) fn wait(&self, id: u64, queues: GpuQueues, wake: impl FnOnce()) -> Result<()> {
        let handles = self.handles.lock().unwrap();
        if handles.closed {
            return Err(Error::Unsupported("GAL sync manager closed"));
        }
        let point = handles.list.iter().find(|point| point.id == id).cloned();
        drop(handles);
        let Some(point) = point else {
            return Ok(());
        };
        let start = HostInstant::now();
        point.wait(queues, || {
            self.flush_requested.store(true, Ordering::Release);
            wake();
        })?;
        self.wait_ns.fetch_add(
            start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
            Ordering::Relaxed,
        );
        Ok(())
    }
    /// Checked after every command: a plain load unless a request is set.
    pub(super) fn take_flush_request(&self) -> bool {
        self.flush_requested.load(Ordering::Relaxed)
            && self.flush_requested.swap(false, Ordering::AcqRel)
    }
    pub(super) fn take_wait_duration(&self) -> Duration {
        Duration::from_nanos(self.wait_ns.swap(0, Ordering::AcqRel))
    }
    pub(super) fn cleanup(&self) -> Result<()> {
        let mut handles = self.handles.lock().unwrap();
        while let Some(point) = handles.list.front() {
            if !point.ready()? {
                break;
            }
            let point = handles.list.pop_front().unwrap();
            handles.first = point.id.wrapping_add(1);
            let fences = std::mem::take(&mut point.state.lock().unwrap().fences);
            drop(handles);
            drop(fences);
            handles = self.handles.lock().unwrap();
        }
        Ok(())
    }
    /// Forgets a retired producer's sync points once their work is complete,
    /// so the next producer's identifiers start again from zero.
    pub(super) fn reset(&self) -> Result<()> {
        self.cleanup()?;
        let mut handles = self.handles.lock().unwrap();
        if !handles.list.is_empty() {
            return Err(Error::Unsupported("GAL sync points outlive their producer"));
        }
        handles.first = 0;
        self.flush_requested.store(false, Ordering::Release);
        self.wait_ns.store(0, Ordering::Relaxed);
        Ok(())
    }
    pub(super) fn close(&self) {
        let mut handles = self.handles.lock().unwrap();
        handles.closed = true;
        for point in &handles.list {
            point.state.lock().unwrap().closed = true;
            point.changed.notify_all();
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unassigned_sync_cannot_be_reported_as_completed() {
        let sync = SyncManager::default();
        let point = sync.create(4, SyncSubmission::Deferred).unwrap();
        assert_eq!(sync.current().unwrap(), 0);
        point.assign(Vec::new(), None);
        assert_eq!(sync.current().unwrap(), 4);
        sync.cleanup().unwrap();
        assert_eq!(sync.current().unwrap(), 5);
        sync.wait(4, GpuQueues::ALL, || {
            panic!("completed sync must not flush")
        })
        .unwrap();
    }
    #[test]
    fn close_releases_a_caller_waiting_for_sync_publication() {
        let sync = Arc::new(SyncManager::default());
        sync.create(2, SyncSubmission::Immediate).unwrap();
        let other = sync.clone();
        let caller = std::thread::spawn(move || other.wait(2, GpuQueues::ALL, || {}));
        sync.close();
        assert!(caller.join().unwrap().is_err());
    }
}
