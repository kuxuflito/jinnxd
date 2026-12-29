//! Direct output descriptor accounting performed by the actual PCM consumer.
use crate::device::DeviceError;
use std::{
    collections::VecDeque,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectPlaybackProgress {
    pub played_frames: u64,
    pub playing_address: Option<u64>,
}

struct Node {
    sequence: u64,
    address: u64,
    frames: u64,
    next: OnceLock<Arc<Node>>,
}
struct Owned {
    nodes: VecDeque<Arc<Node>>,
    next_sequence: u64,
    reserved: usize,
}
pub(crate) struct DirectBufferQueue {
    owned: Mutex<Owned>,
    completed: AtomicU64,
    played: AtomicU64,
}
/// Reserved by the direct producer before PCM publication, then published after
/// the initial upload. Dropping an unpublished token releases its reservation.
pub struct PreparedDirectBuffer {
    owner: Arc<DirectBufferQueue>,
    node: Option<Arc<Node>>,
}
impl Drop for PreparedDirectBuffer {
    fn drop(&mut self) {
        if self.node.is_some() {
            self.owner.owned.lock().unwrap().reserved -= 1;
        }
    }
}

pub(crate) struct DirectBufferConsumer {
    cursor: Arc<Node>,
    remaining: Option<u64>,
}
impl DirectBufferQueue {
    pub(crate) fn new() -> (Arc<Self>, DirectBufferConsumer) {
        let stub = Arc::new(Node {
            sequence: 0,
            address: 0,
            frames: 0,
            next: OnceLock::new(),
        });
        let queue = Arc::new(Self {
            owned: Mutex::new(Owned {
                nodes: VecDeque::from([stub.clone()]),
                next_sequence: 1,
                reserved: 0,
            }),
            completed: AtomicU64::new(0),
            played: AtomicU64::new(0),
        });
        (
            queue,
            DirectBufferConsumer {
                cursor: stub,
                remaining: None,
            },
        )
    }
    fn reclaim(&self, owned: &mut Owned) -> u64 {
        let completed = self.completed.load(Ordering::Acquire);
        // Keep the acknowledged cursor itself. The consumer drops its previous
        // cursor before acknowledging it; every callback Arc drop has an owner.
        while owned
            .nodes
            .front()
            .is_some_and(|node| node.sequence < completed)
        {
            owned.nodes.pop_front();
        }
        completed
    }
    pub(crate) fn prepare(
        self: &Arc<Self>,
        address: u64,
        frames: u64,
    ) -> Result<PreparedDirectBuffer, DeviceError> {
        let mut owned = self.owned.lock().unwrap();
        self.reclaim(&mut owned);
        let reserved = owned
            .reserved
            .checked_add(1)
            .ok_or(DeviceError::QueueFull)?;
        owned
            .nodes
            .try_reserve(reserved)
            .map_err(|_| DeviceError::Allocation)?;
        let sequence = owned.next_sequence;
        owned.next_sequence = sequence.checked_add(1).ok_or(DeviceError::InvalidBuffer)?;
        let node = Arc::new(Node {
            sequence,
            address,
            frames,
            next: OnceLock::new(),
        });
        owned.reserved = reserved;
        Ok(PreparedDirectBuffer {
            owner: self.clone(),
            node: Some(node),
        })
    }
    pub(crate) fn publish(
        self: &Arc<Self>,
        mut prepared: PreparedDirectBuffer,
    ) -> Result<(), DeviceError> {
        if !Arc::ptr_eq(self, &prepared.owner) {
            return Err(DeviceError::InvalidBuffer);
        }
        let mut owned = self.owned.lock().unwrap();
        let node = prepared.node.as_ref().unwrap();
        if node.sequence <= owned.nodes.back().unwrap().sequence {
            return Err(DeviceError::InvalidBuffer);
        }
        let node = prepared.node.take().unwrap();
        // Preparation reserved deque capacity before PCM publication. The
        // release publication of next is the descriptor enqueue boundary.
        let previous = owned.nodes.back().unwrap().clone();
        owned.nodes.push_back(node.clone());
        owned.reserved -= 1;
        previous
            .next
            .set(node)
            .unwrap_or_else(|_| unreachable!("direct descriptor tail reused"));
        Ok(())
    }
    pub(crate) fn progress(&self) -> DirectPlaybackProgress {
        let mut owned = self.owned.lock().unwrap();
        let completed = self.reclaim(&mut owned);
        DirectPlaybackProgress {
            played_frames: self.played.load(Ordering::Acquire),
            playing_address: owned
                .nodes
                .iter()
                .find(|node| node.sequence > completed)
                .map(|node| node.address),
        }
    }
}
impl Drop for DirectBufferQueue {
    fn drop(&mut self) {
        // The consumer cursor is gone before queue ownership is released.
        // Drop in enqueue order so every successor retains its deque reference;
        // an arbitrarily long stopped backlog never drops a recursive Arc chain.
        let owned = self.owned.get_mut().unwrap();
        while let Some(node) = owned.nodes.pop_front() {
            drop(node);
        }
    }
}
impl DirectBufferConsumer {
    /// Returns whether a buffer completed.
    pub(crate) fn consume(&mut self, queue: &DirectBufferQueue, mut available: u64) -> bool {
        let mut completed_any = false;
        while available > 0 {
            let Some(next) = self.cursor.next.get() else {
                // Frames played past the last queued buffer are discarded;
                // buffers queued later do not count them.
                break;
            };
            let remaining = self.remaining.get_or_insert(next.frames);
            let played = (*remaining).min(available);
            *remaining -= played;
            available -= played;
            queue.played.fetch_add(played, Ordering::Release);
            if *remaining == 0 {
                let next = next.clone();
                let completed = next.sequence;
                self.cursor = next;
                self.remaining = None;
                queue.completed.store(completed, Ordering::Release);
                completed_any = true;
            }
        }
        completed_any
    }
}
