//! Room in the executor's work transport. A call that queues work claims its room first,
//! before it takes the objects lock or changes guest-visible state, and waits there while the
//! executor is too far behind, as a console driver blocks the submitting thread on a full
//! command FIFO. The executor's progress then never depends on a thread blocked here: a
//! blocked thread holds no lock, and a CPU event release, which a parked acquire may wait for,
//! never waits for room.
use super::{Submissions, WORK_CAPACITY, Work, transport::Reservation, work_capacity};
use crate::{entries::Driver, guest};
use jinnxd_cpu::guest::HostCall;
use jinnxd_gpu::HostDriverError;
use jinnxd_kernel::{HostWait, ReadableEvent, WritableEvent, wait_in_host_function};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Outstanding work items at which a new claim waits. The room above it takes the items a
/// call adds beyond its claim, the image mapping changes a pool change derives, and CPU event
/// releases; each guest thread is in at most one call. The 4096 items assume one pool change
/// derives far fewer image mapping changes than that; a call that finds the room above the
/// limit full fails with the capacity error.
const WAITING_LIMIT: usize = WORK_CAPACITY - 4096;
/// How long a waiting claim sleeps before it checks for room and a failed timeline again.
const ROOM_WAIT_NANOSECONDS: i64 = 100_000_000;

/// The threads waiting for room and the event the executor signals when it retires work.
pub(super) struct RoomWaiters {
    available: ReadableEvent,
    returned: WritableEvent,
    waiters: AtomicUsize,
}

/// Room claimed for work items; the room not used returns when it drops.
pub(crate) struct WorkClaim<'a> {
    submissions: &'a Submissions,
    count: usize,
    /// The index of the entry that claimed the room, which a full transport names.
    entry: u64,
}
impl<'a> WorkClaim<'a> {
    /// A transport position for one work item, from the claimed room or, beyond it, from the
    /// room above the waiting limit. A position dropped unpublished stays outstanding until
    /// `Submissions::retire`.
    pub(super) fn reserve(&mut self) -> Result<Reservation<'a, Work>, HostDriverError> {
        if self.count > 0 {
            self.count -= 1;
        } else if !self.submissions.try_claim(1, WORK_CAPACITY) {
            return Err(work_capacity(self.entry));
        }
        // Positions in use stay near the outstanding items, but a cancelled position is
        // retired at once and keeps its slot until the executor takes it, so the transport can
        // be full below the capacity.
        self.submissions.work.reserve().ok_or_else(|| {
            self.submissions.retire();
            work_capacity(self.entry)
        })
    }
    pub(crate) fn push(&mut self, work: Work) -> Result<(), HostDriverError> {
        self.reserve()?.publish(work);
        Ok(())
    }
}
impl Drop for WorkClaim<'_> {
    fn drop(&mut self) {
        if self.count > 0 {
            self.submissions
                .outstanding
                .fetch_sub(self.count, Ordering::Release);
        }
    }
}

impl Submissions {
    /// Claims room for `count` work items, waiting while the executor is behind. `None` when
    /// the wait was interrupted: the call restarts, and must return without further effects.
    ///
    /// An entry that queues work only on some paths, decided under the objects lock, claims
    /// on every call: deciding first would need the entry to repeat safely up to that
    /// decision. Such entries run at load time or a few times a frame, so the unused claim's
    /// second atomic and a wait for room that ends in queueing nothing cost little.
    pub(crate) fn claim<'a>(
        &'a self,
        call: &mut HostCall<'_>,
        driver: &Driver,
        count: usize,
    ) -> guest::Result<Option<WorkClaim<'a>>> {
        if !self.try_claim(count, WAITING_LIMIT) && !self.wait_for_room(call, driver, count)? {
            return Ok(None);
        }
        Ok(Some(WorkClaim {
            submissions: self,
            count,
            entry: call.data(),
        }))
    }
    fn try_claim(&self, count: usize, limit: usize) -> bool {
        self.outstanding
            .fetch_update(Ordering::AcqRel, Ordering::Relaxed, |outstanding| {
                (outstanding + count <= limit).then_some(outstanding + count)
            })
            .is_ok()
    }
    /// Waits until `count` items fit under the waiting limit and claims them; false when the
    /// wait was interrupted and the call restarts.
    #[cold]
    fn wait_for_room(
        &self,
        call: &mut HostCall<'_>,
        driver: &Driver,
        count: usize,
    ) -> guest::Result<bool> {
        let room = self.room.get_or_init(|| {
            let (available, returned) = driver.timeline().host_wait_event();
            RoomWaiters {
                available,
                returned,
                waiters: AtomicUsize::new(0),
            }
        });
        room.waiters.fetch_add(1, Ordering::SeqCst);
        let result = (|| {
            loop {
                room.available.clear();
                // Pairs with the executor's fence before its waiter check.
                std::sync::atomic::fence(Ordering::SeqCst);
                if self.try_claim(count, WAITING_LIMIT) {
                    return Ok(true);
                }
                if let Some(failure) = driver.timeline().failure() {
                    return Err(call.fail(Box::new(failure)));
                }
                driver.wake_executor();
                match wait_in_host_function(&room.available, ROOM_WAIT_NANOSECONDS)
                    .map_err(|error| call.fail(Box::new(error)))?
                {
                    HostWait::Interrupted => {
                        call.restart();
                        return Ok(false);
                    }
                    HostWait::Signaled | HostWait::TimedOut => {}
                }
            }
        })();
        room.waiters.fetch_sub(1, Ordering::SeqCst);
        result
    }
    /// Wakes the threads waiting for room, after the executor retired work.
    pub(super) fn signal_room(&self) {
        let Some(room) = self.room.get() else {
            return;
        };
        // Pairs with a waiter's fence between its registration and its room check.
        std::sync::atomic::fence(Ordering::SeqCst);
        if room.waiters.load(Ordering::SeqCst) != 0 {
            room.returned.signal();
        }
    }
}
