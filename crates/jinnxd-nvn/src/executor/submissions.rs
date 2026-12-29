//! The work queued for the executor and the batch storage each queue keeps between uses.
use super::{
    BATCHES_PER_QUEUE, Batch, InlineStep, MAX_BATCH_CHUNKS, Steps, Wait, Work, WorkClaim,
    published_waits::PublishedWaits, queue_slots, transport::Transport, unreached_error,
    work_claims,
};
use crate::{
    commands, entries::Driver, event::CpuSignals, guest, objects::Objects, pools, sync,
    timeline::Timeline,
};
use jinnxd_gpu::HostDriverError;
use jinnxd_kernel::{HostWait, ReadableEvent, WritableEvent, wait_in_host_function};
use std::{
    collections::VecDeque,
    sync::{
        OnceLock,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
};

/// The work queued for the executor, with storage provisioned before submission.
pub(crate) struct Submissions {
    pub(super) work: Transport<Work>,
    pub(super) outstanding: AtomicUsize,
    /// The event waits the CPU can signal, each published from the point its queue reaches it.
    pub(crate) published_waits: PublishedWaits,
    buffers: Box<[OnceLock<BatchBuffers>]>,
    pub(super) released_pools: Transport<u32>,
    pub(super) released_images: Transport<Vec<u32>>,
    pub(super) room: OnceLock<work_claims::RoomWaiters>,
}
pub(super) struct BatchBuffers {
    batches: Transport<Box<Batch>>,
    available: ReadableEvent,
    returned: WritableEvent,
    waiters: AtomicUsize,
    present: AtomicU64,
    /// The command and control memory the queue's submits charged since the last reset. They
    /// are atomics because a game thread's submit adds to them while another game thread reads
    /// or resets them through the queue's getters.
    command_memory_used: AtomicU64,
    control_memory_used: AtomicU64,
    /// The queue's waits and event releases submitted, and those the executor has passed or
    /// written. A wait the CPU can signal is published at its submission while they are equal.
    /// A submitting thread holds the submitted count, with `SYNCS_HELD` set, from its first
    /// wait or event release until its work is published, so the count follows the order of
    /// the queue's work even when threads submit to one queue at once.
    syncs_submitted: AtomicU64,
    syncs_executed: AtomicU64,
}
/// Set in a queue's submitted sync count while a submitting thread holds it.
const SYNCS_HELD: u64 = 1 << 63;
/// A queue's submitted sync count held by one submitting thread, and the waits and event
/// releases pending before its work. Dropping it stores the count back unchanged; `add`
/// stores it with the submission's waits and releases.
pub(crate) struct HeldSyncs<'a> {
    count: &'a AtomicU64,
    submitted: u64,
    pending: u64,
}
impl HeldSyncs<'_> {
    /// Adds `count` waits and event releases to the count, after their work is published: the
    /// executor may count them executed first, but no thread reads the count until then.
    pub(crate) fn add(self, count: u64) {
        self.count.store(self.submitted + count, Ordering::Release);
        std::mem::forget(self);
    }
}
impl Drop for HeldSyncs<'_> {
    fn drop(&mut self) {
        self.count.store(self.submitted, Ordering::Release);
    }
}
/// Bounds all pending and parked work together, including ordinary roots and resource work.
pub(super) const WORK_CAPACITY: usize = 16384;
/// Queue arena slots supported by one driver; queue creation is the provisioning point.
pub(super) const MAX_QUEUES: usize = 256;

impl Default for Submissions {
    fn default() -> Self {
        Self {
            work: Transport::new(WORK_CAPACITY),
            outstanding: AtomicUsize::new(0),
            published_waits: PublishedWaits::default(),
            buffers: (0..MAX_QUEUES).map(|_| OnceLock::new()).collect(),
            released_pools: Transport::new(WORK_CAPACITY),
            released_images: Transport::new(WORK_CAPACITY),
            room: OnceLock::new(),
        }
    }
}

impl Submissions {
    /// Object creation reclaims indices only after the executor releases their host resources.
    pub(crate) fn reclaim(&self, objects: &mut Objects) {
        while let Some(id) = self.released_pools.pop() {
            objects.pools.recycle(id);
        }
        while let Some(ids) = self.released_images.pop() {
            objects.images.recycle(&ids);
        }
    }
    pub(crate) fn prepare_queue(
        &self,
        call: &jinnxd_cpu::guest::HostCall<'_>,
        queue: u32,
        timeline: &Timeline,
    ) -> Result<(), HostDriverError> {
        let buffers = self
            .buffers
            .get(queue as usize)
            .ok_or_else(|| queue_slots(call.data()))?;
        buffers.get_or_init(|| {
            let buffers = Transport::new(BATCHES_PER_QUEUE);
            for _ in 0..BATCHES_PER_QUEUE {
                assert!(buffers.push(Box::new(Batch::new())).is_ok());
            }
            let (available, returned) = timeline.host_wait_event();
            BatchBuffers {
                batches: buffers,
                available,
                returned,
                waiters: AtomicUsize::new(0),
                present: AtomicU64::new(0),
                command_memory_used: AtomicU64::new(0),
                control_memory_used: AtomicU64::new(0),
                syncs_submitted: AtomicU64::new(0),
                syncs_executed: AtomicU64::new(0),
            }
        });
        self.reset_memory_usage(queue);
        Ok(())
    }
    /// Holds `queue`'s submitted sync count, waiting while another submitting thread holds it.
    pub(crate) fn hold_syncs(&self, queue: u32) -> HeldSyncs<'_> {
        let buffers = self.buffers(queue);
        let mut submitted = buffers
            .syncs_submitted
            .fetch_or(SYNCS_HELD, Ordering::Acquire);
        if submitted & SYNCS_HELD != 0 {
            submitted = wait_for_syncs(&buffers.syncs_submitted);
        }
        // Pairs with `sync_executed`: a withdrawal before it is visible.
        let executed = buffers.syncs_executed.load(Ordering::Acquire);
        HeldSyncs {
            count: &buffers.syncs_submitted,
            submitted,
            pending: submitted - executed,
        }
    }
    /// Counts a wait the executor passed or an event release it wrote on `queue`; only the
    /// executor calls it.
    pub(super) fn sync_executed(&self, queue: u32) {
        let executed = &self.buffers(queue).syncs_executed;
        executed.store(executed.load(Ordering::Relaxed) + 1, Ordering::Release);
    }
    fn buffers(&self, queue: u32) -> &BatchBuffers {
        self.buffers[queue as usize]
            .get()
            .expect("queue creation provisions batches")
    }
    pub(crate) fn memory_usage(&self, queue: u32) -> crate::queue::MemoryUsage {
        let buffers = self.buffers(queue);
        crate::queue::MemoryUsage {
            command: buffers.command_memory_used.load(Ordering::Relaxed),
            control: buffers.control_memory_used.load(Ordering::Relaxed),
        }
    }
    pub(crate) fn reset_memory_usage(&self, queue: u32) {
        let buffers = self.buffers(queue);
        buffers.command_memory_used.store(0, Ordering::Relaxed);
        buffers.control_memory_used.store(0, Ordering::Relaxed);
    }
    pub(super) fn recycle(&self, queue: u32, mut batch: Box<Batch>) {
        batch.plan.clear();
        batch.next_chunk = 0;
        batch.fences.clear();
        batch.releases.clear();
        batch.waits.clear();
        batch.deferred.clear();
        batch.pool_pages = None;
        batch.started = false;
        assert!(
            self.buffers(queue).batches.push(batch).is_ok(),
            "each queue owns eight batches"
        );
        let buffers = self.buffers(queue);
        // Pair with waiter registration before its second batch read.
        std::sync::atomic::fence(Ordering::SeqCst);
        if buffers.waiters.load(Ordering::SeqCst) != 0 {
            buffers.returned.signal();
        }
    }
    pub(super) fn retire(&self) {
        self.outstanding.fetch_sub(1, Ordering::Release);
    }
    /// Current count of queued work items not yet retired by the executor.
    pub(crate) fn outstanding(&self) -> usize {
        self.outstanding.load(Ordering::Relaxed)
    }
    pub(crate) fn fence(
        &self,
        claim: &mut WorkClaim<'_>,
        queue: u32,
        timeline: &Timeline,
    ) -> Result<u64, HostDriverError> {
        if let Some(value) = timeline.failed_issue() {
            return Ok(value);
        }
        let publication = claim.reserve()?;
        let (value, dependency) = match timeline.reserve("nvnQueueFenceSync") {
            Ok(fence) => fence,
            Err(error) => {
                drop(publication);
                self.retire();
                timeline.wake_executor();
                return Err(error);
            }
        };
        publication.publish(Work::Commands {
            queue,
            steps: Steps::Inline {
                step: Some(InlineStep::Fence { value, dependency }),
                pools: None,
            },
        });
        Ok(value)
    }
    /// Enqueues the game's flush of `queue`.
    pub(crate) fn flush(
        &self,
        claim: &mut WorkClaim<'_>,
        queue: u32,
    ) -> Result<(), HostDriverError> {
        let publication = claim.reserve()?;
        publication.publish(Work::Commands {
            queue,
            steps: Steps::Inline {
                step: Some(InlineStep::Flush),
                pools: None,
            },
        });
        Ok(())
    }
    /// Enqueues a display position and its storage, and reserves from `release` the fence value
    /// that the presentation's completion reaches; `pools` are the pools the game has
    /// initialized. Returns the position's token and the fence value: the failed value once the
    /// timeline has failed, none without `release`.
    pub(crate) fn present(
        &self,
        claim: &mut WorkClaim<'_>,
        queue: u32,
        address: u64,
        pools: pools::PoolRanges,
        release: Option<&Timeline>,
    ) -> Result<(u64, Option<u64>), HostDriverError> {
        let publication = claim.reserve()?;
        let (value, fence) = match release {
            None => (None, None),
            Some(timeline) => match timeline.failed_issue() {
                Some(value) => (Some(value), None),
                None => match timeline.reserve("nvnQueuePresentTexture") {
                    Ok((value, dependency)) => (Some(value), Some((value, dependency))),
                    Err(error) => {
                        drop(publication);
                        self.retire();
                        timeline.wake_executor();
                        return Err(error);
                    }
                },
            },
        };
        let position = self.buffers(queue).present.fetch_add(1, Ordering::Relaxed) + 1;
        let token = position * MAX_QUEUES as u64 + u64::from(queue);
        publication.publish(Work::Commands {
            queue,
            steps: Steps::Inline {
                step: Some(InlineStep::Present {
                    token,
                    address,
                    fence,
                }),
                pools: Some(pools),
            },
        });
        Ok((token, value))
    }
    /// Waits on capacity exhaustion; the timeout checks terminal completion failures.
    #[cold]
    fn wait_batch(
        &self,
        call: &mut jinnxd_cpu::guest::HostCall<'_>,
        driver: &Driver,
        queue: u32,
    ) -> guest::Result<Option<Box<Batch>>> {
        let buffers = self.buffers(queue);
        buffers.waiters.fetch_add(1, Ordering::SeqCst);
        let result = (|| {
            loop {
                buffers.available.clear();
                if let Some(batch) = buffers.batches.pop() {
                    return Ok(Some(batch));
                }
                if let Some(failure) = driver.timeline().failure() {
                    return Err(call.fail(Box::new(failure)));
                }
                match wait_in_host_function(&buffers.available, 100_000)
                    .map_err(|error| call.fail(Box::new(error)))?
                {
                    HostWait::Interrupted => {
                        call.restart();
                        return Ok(None);
                    }
                    HostWait::Signaled | HostWait::TimedOut => {}
                }
            }
        })();
        buffers.waiters.fetch_sub(1, Ordering::SeqCst);
        result
    }
    pub(crate) fn commands(
        &self,
        call: &mut jinnxd_cpu::guest::HostCall<'_>,
        driver: &Driver,
        queue: u32,
        count: u64,
        handles: u64,
    ) -> guest::Result {
        if count == 0 {
            return Ok(());
        }
        let Some(mut claim) = self.claim(call, driver, 1)? else {
            return Ok(());
        };
        let buffers = self.buffers(queue);
        let mut batch = match buffers.batches.pop() {
            Some(batch) => batch,
            None => match self.wait_batch(call, driver, queue)? {
                Some(batch) => batch,
                None => return Ok(()),
            },
        };
        batch.pools = driver.pool_ranges();
        let mut publication = None;
        let mut held = None;
        let mut memory_used = crate::queue::MemoryUsage::default();
        let decoded: guest::Result = (|| {
            let reader = driver.recording_objects.recordings.read();
            for index in 0..count {
                let handle = guest::read_u64(call, handles + index * 8)?;
                let usage = commands::reach(&reader, handle, &mut batch.plan, MAX_BATCH_CHUNKS)
                    .map_err(|unreached| unreached_error(call, unreached))?;
                memory_used.add(usage);
            }
            drop(reader);
            // The hold comes before the publication position, so the queue's work follows the
            // order of the held counts.
            if sync::orders_queue(driver, &batch.plan) {
                held = Some(self.hold_syncs(queue));
            }
            publication = Some(claim.reserve().map_err(|error| call.fail(error))?);
            if !batch.plan.at_submit.is_empty() {
                let fences = batch.plan.fences;
                if driver.timeline().failed_issue().is_none() {
                    for _ in 0..fences {
                        batch.fences.push(
                            driver
                                .timeline()
                                .reserve("nvnQueueSubmitCommands")
                                .map_err(|error| call.fail(error))?,
                        );
                    }
                }
                let mut decoded = sync::Decoded {
                    chunks: &mut batch.plan.chunks,
                    recordings: &batch.plan.recordings,
                    at_submit: &batch.plan.at_submit,
                    fences: &batch.fences,
                    deferred: &mut batch.deferred,
                    releases: &mut batch.releases,
                    waits: &mut batch.waits,
                    queue,
                    pending_syncs: held.as_ref().map_or(0, |held| held.pending),
                };
                sync::decode(call, driver, &mut decoded)?;
            }
            Ok(())
        })();
        if let Err(error) = decoded {
            if let Some(publication) = publication.take() {
                drop(publication);
                self.retire();
                driver.wake_executor();
            }
            for &(value, _) in &batch.fences {
                driver.timeline().cancel(value);
            }
            let published = batch.waits.iter().any(|wait| match wait {
                Wait::Event(acquire) => acquire.cpu_signals == CpuSignals::FromSubmission,
                _ => false,
            });
            if published {
                self.published_waits.withdraw(queue as usize);
            }
            drop(held);
            batch.clear_to_start();
            self.recycle(queue, batch);
            return Err(error);
        }
        buffers
            .command_memory_used
            .fetch_add(memory_used.command, Ordering::Relaxed);
        buffers
            .control_memory_used
            .fetch_add(memory_used.control, Ordering::Relaxed);
        let syncs = (batch.waits.len() + batch.releases.len()) as u64;
        publication
            .expect("decoding reserves a publication position")
            .publish(Work::Commands {
                queue,
                steps: Steps::Recording(batch),
            });
        if let Some(held) = held {
            held.add(syncs);
        }
        Ok(())
    }
    pub(super) fn take(&self, work: &mut VecDeque<Work>) {
        while let Some(item) = self.work.pop() {
            work.push_back(item);
        }
    }
}

/// Waits until no other submitting thread holds a queue's submitted sync count, then holds it.
/// Only threads that submit to one queue at once meet here.
#[cold]
fn wait_for_syncs(submitted: &AtomicU64) -> u64 {
    loop {
        std::thread::yield_now();
        let current = submitted.fetch_or(SYNCS_HELD, Ordering::Acquire);
        if current & SYNCS_HELD == 0 {
            return current;
        }
    }
}
